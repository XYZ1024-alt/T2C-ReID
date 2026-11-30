"""Offline tests for Prototype-Guided Orthogonal Subspace TFC."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
from transformers import SiglipConfig, SiglipModel

from scripts.experiments.probe_wise_ft import probe_wise_ft
from scripts.train import main as train_main
from t2c_reid.configuration import compose_training_config
from t2c_reid.features import l2_normalize
from t2c_reid.jobs.siglip2_reid import Siglip2LoadResult, build_training_job
from t2c_reid.model import T2CReIDModel
from t2c_reid.ortho import (
    ORTHO_MODE_SPECTRAL,
    NuisanceSubspaceProjector,
    NuisanceSubspaceProjectorConfig,
    OrthoStrengthSchedule,
    RawVisualPrototypeBank,
    build_nuisance_prior_basis,
    build_nuisance_prior_covariance,
    cholesky_orthonormalize,
    spectral_top_eigenvectors,
)
from t2c_reid.prompts import PromptBank, PromptConfig
from t2c_reid.siglip2_backbone import (
    TransformersSiglip2ImageEncoder,
    TransformersSiglip2TextEncoder,
)
from t2c_reid.tfc import CameraAwareTFCBank
from t2c_reid.training import (
    Stage2LossConfig,
    Stage2LossInputs,
    TrainingBatch,
    stage2_loss_breakdown,
)


class _TinyFixedSiglipTokenizer:
    """Offline right-padded Gemma-like tokenizer fixture for tiny SiglipModel."""

    bos_token_id = 2
    eos_token_id = 1
    pad_token_id = 0
    padding_side = "right"
    model_input_names = ["input_ids"]

    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        **_: object,
    ) -> dict[str, list[int]]:
        ids = [
            3 + (sum(ord(ch) * (i + 1) for i, ch in enumerate(word)) % (self.vocab_size - 3))
            for word in text.split()
        ]
        if add_special_tokens:
            ids = [*ids, self.eos_token_id]
        return {"input_ids": ids}


class _TinyFixedImageProcessor:
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]

    def __init__(self, image_size: int = 16):
        self.size = {"height": image_size, "width": image_size}


def _tiny_fixed_siglip(
    *,
    hidden_size: int = 16,
    vocab_size: int = 128,
    max_position_embeddings: int = 24,
    image_size: int = 16,
    patch_size: int = 4,
) -> SiglipModel:
    torch.manual_seed(7)
    config = SiglipConfig(
        vision_config={
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "image_size": image_size,
            "patch_size": patch_size,
        },
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "max_position_embeddings": max_position_embeddings,
            "projection_size": hidden_size,
        },
    )
    return SiglipModel(config)


def _tiny_fixed_loader(
    *,
    hidden_size: int = 16,
    vocab_size: int = 128,
    image_size: int = 16,
    patch_size: int = 4,
):
    def _load(_model_name: str) -> Siglip2LoadResult:
        model = _tiny_fixed_siglip(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            image_size=image_size,
            patch_size=patch_size,
        )
        return Siglip2LoadResult(
            model=model,
            image_processor=_TinyFixedImageProcessor(image_size=image_size),
            tokenizer=_TinyFixedSiglipTokenizer(vocab_size=vocab_size),
        )

    return _load


def _build_prcc_fixture(root: Path) -> Path:
    rgb = root / "rgb"
    for split, specs in (
        (
            "train",
            [
                ("001", "A", 3),
                ("001", "B", 2),
                ("001", "C", 3),
                ("002", "A", 3),
                ("002", "B", 2),
                ("002", "C", 3),
                ("003", "A", 3),
                ("003", "B", 2),
                ("003", "C", 3),
                ("004", "A", 3),
                ("004", "B", 2),
                ("004", "C", 3),
            ],
        ),
    ):
        for pid, cam, count in specs:
            d = rgb / split / pid
            d.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                color = (
                    (int(pid) * 53 + ord(cam) * 19 + idx * 11) % 256,
                    (int(pid) * 29 + idx * 37) % 256,
                    (ord(cam) * 41 + idx * 17) % 256,
                )
                Image.new("RGB", (16, 16), color).save(
                    d / f"{cam}_cropped_rgb{idx:03d}.jpg"
                )
    for cam in ("A", "B", "C"):
        for pid in ("005", "006"):
            d = rgb / "test" / cam / pid
            d.mkdir(parents=True, exist_ok=True)
            for idx in range(2):
                color = (
                    (int(pid) * 47 + ord(cam) * 23 + idx * 13) % 256,
                    (int(pid) * 31 + idx * 19) % 256,
                    (ord(cam) * 37 + idx * 29) % 256,
                )
                Image.new("RGB", (16, 16), color).save(
                    d / f"cropped_rgb{idx:03d}.jpg"
                )
    return root


class CholeskyOrthonormalizeTest(unittest.TestCase):
    def test_smooth_orthonormal_and_finite_grad_at_orthonormal_init(self):
        # At M = B_0 (already orthonormal), eigenvalues of G = M M^T are degenerate (=1).
        # Cholesky Gram must remain exact and produce finite gradients without eigh NaNs.
        torch.manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(32, 6), mode="reduced")
        b0 = q.transpose(0, 1).unsqueeze(0).repeat(4, 1, 1).clone().requires_grad_(True)

        u = cholesky_orthonormalize(b0, eps=1e-6)
        self.assertEqual(u.dtype, torch.float32)
        self.assertEqual(tuple(u.shape), (4, 32, 6))

        gram = torch.bmm(u.transpose(-1, -2), u)
        eye = torch.eye(6).unsqueeze(0).expand(4, 6, 6)
        self.assertTrue(torch.allclose(gram, eye, atol=1e-5))

        loss = (u * torch.randn_like(u)).sum()
        loss.backward()
        self.assertIsNotNone(b0.grad)
        self.assertTrue(bool(torch.all(torch.isfinite(b0.grad))))

    def test_rank_collapse_stress_produces_finite_outputs_and_gradients(self):
        # Identical rows collapse rank to 1; regularized Cholesky must never crash or NaN.
        row = torch.randn(1, 1, 16)
        collapsed = row.repeat(2, 4, 1).clone().requires_grad_(True)

        u = cholesky_orthonormalize(collapsed, eps=1e-6)
        self.assertTrue(bool(torch.all(torch.isfinite(u))))
        u.square().sum().backward()
        self.assertIsNotNone(collapsed.grad)
        self.assertTrue(bool(torch.all(torch.isfinite(collapsed.grad))))

    def test_scale_invariance_and_real_autocast_fp32(self):
        torch.manual_seed(1)
        m = torch.randn(3, 4, 24)
        u1 = cholesky_orthonormalize(m)
        u2 = cholesky_orthonormalize(m * 1e-3)
        u3 = cholesky_orthonormalize(m * 1e3)
        self.assertTrue(torch.allclose(u1, u2, atol=1e-4))
        self.assertTrue(torch.allclose(u1, u3, atol=1e-4))

        m_grad = m.clone().requires_grad_(True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            u_ac = cholesky_orthonormalize(m_grad)
            self.assertEqual(u_ac.dtype, torch.float32)
            loss = u_ac.square().sum()
        loss.backward()
        self.assertTrue(bool(torch.all(torch.isfinite(m_grad.grad))))

        if torch.cuda.is_available():
            for dtype in (torch.bfloat16, torch.float16):
                m_gpu = m.cuda().clone().requires_grad_(True)
                with torch.autocast(device_type="cuda", dtype=dtype):
                    u_gpu = cholesky_orthonormalize(m_gpu)
                    self.assertEqual(u_gpu.dtype, torch.float32)
                    (u_gpu * torch.randn_like(u_gpu)).sum().backward()
                gram = torch.bmm(u_gpu.detach().transpose(-1, -2), u_gpu.detach())
                eye = torch.eye(4, device="cuda").unsqueeze(0).expand(3, 4, 4)
                self.assertTrue(torch.allclose(gram, eye, atol=1e-4))
                self.assertTrue(bool(torch.all(torch.isfinite(m_gpu.grad))))


class TextPriorBasisTest(unittest.TestCase):
    def test_encode_token_ids_matches_official_fixed_siglip_text_model(self):
        model = _tiny_fixed_siglip(hidden_size=16).eval()
        tokenizer = _TinyFixedSiglipTokenizer()
        encoder = TransformersSiglip2TextEncoder(
            model,
            context_length=2,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            left_padding=False,
            include_bos_token=False,
            mask_padding=False,
        ).eval()
        phrases = ["a photo of a red coat .", "a photo of a blue jacket ."]
        token_seqs = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in phrases]
        max_len = model.text_model.embeddings.position_embedding.weight.shape[0]
        official_ids = torch.tensor(
            [
                [*seq, tokenizer.eos_token_id]
                + [tokenizer.pad_token_id] * (max_len - len(seq) - 1)
                for seq in token_seqs
            ],
            dtype=torch.long,
        )
        with torch.no_grad():
            actual = encoder.encode_token_ids(token_seqs)
            official = l2_normalize(model.text_model(input_ids=official_ids).pooler_output)
        self.assertTrue(torch.allclose(actual, official, atol=1e-6))

    def test_group_centering_removes_shared_person_cone_direction(self):
        # Construct an encoder whose outputs are dominated by a shared cone vector
        # plus small orthogonal within-group attribute variations.
        torch.manual_seed(2)
        dim = 16
        cone = torch.zeros(dim)
        cone[0] = 10.0

        class _ConeEncoder:
            def encode_token_ids(self, seqs, device=None):
                vecs = []
                for idx, _ in enumerate(seqs):
                    v = cone.clone()
                    # Vary only dimensions 1..5 across phrases.
                    v[1 + (idx % 5)] += 0.5 + 0.1 * idx
                    vecs.append(v)
                return l2_normalize(torch.stack(vecs))

        tokenizer = _TinyFixedSiglipTokenizer()
        groups = (
            ("a red coat .", "a blue coat .", "a green coat ."),
            ("bright sunlight .", "dim shadow .", "indoor light ."),
        )
        b0 = build_nuisance_prior_basis(
            _ConeEncoder(),
            tokenizer,
            rank=3,
            prompt_groups=groups,
        )
        self.assertEqual(tuple(b0.shape), (3, dim))
        self.assertTrue(torch.allclose(b0 @ b0.T, torch.eye(3), atol=1e-5))
        # Component along the shared cone direction (axis 0) must be nearly eliminated.
        cone_unit = l2_normalize(cone.unsqueeze(0))[0]
        self.assertLess(float((b0 @ cone_unit).abs().max()), 0.1)

    def test_all_presets_build_orthonormal_basis_and_reject_overflow_rank(self):
        model = _tiny_fixed_siglip(hidden_size=24).eval()
        tokenizer = _TinyFixedSiglipTokenizer()
        encoder = TransformersSiglip2TextEncoder(
            model,
            context_length=2,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            left_padding=False,
            include_bos_token=False,
            mask_padding=False,
        ).eval()
        for preset in ("unified", "clothes", "camera_env"):
            b0 = build_nuisance_prior_basis(encoder, tokenizer, rank=4, preset=preset)
            self.assertEqual(tuple(b0.shape), (4, 24))
            self.assertTrue(torch.allclose(b0 @ b0.T, torch.eye(4), atol=1e-5))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            build_nuisance_prior_basis(encoder, tokenizer, rank=20, preset="camera_env")
        with self.assertRaisesRegex(ValueError, "strictly less"):
            build_nuisance_prior_basis(encoder, tokenizer, rank=24, preset="unified")


class NuisanceProjectorAndScheduleTest(unittest.TestCase):
    def test_zero_init_identity_strict_orthogonality_and_detach_tokens(self):
        torch.manual_seed(3)
        q, _ = torch.linalg.qr(torch.randn(16, 4), mode="reduced")
        b0 = q.transpose(0, 1)
        projector = NuisanceSubspaceProjector(
            b0,
            NuisanceSubspaceProjectorConfig(
                feature_dim=16,
                rank=4,
                mode="adaptive",
                attn_dim=8,
                num_heads=2,
                dropout=0.0,
                detach_tokens=True,
                project_text=True,
            ),
        )
        fv = torch.randn(3, 16, requires_grad=True)
        tokens = torch.randn(3, 9, 16, requires_grad=True)

        # Strength 0 returns visual_raw bitwise while keeping basis_u differentiable.
        out0 = projector(fv, tokens, strength=0.0)
        self.assertTrue(torch.equal(out0.visual_ortho, fv))
        # At step 0 (zero-init out_proj / ffn_out), M(x) == B_0 so prior_loss ~ 0.
        self.assertLess(float(projector.prior_loss(out0.basis_u).detach()), 1e-5)

        # Strength 1 enforces strict orthogonality U^T f_v_perp == 0 and projected grad on fv.
        out1 = projector(fv, tokens, strength=1.0)
        residual = torch.bmm(out1.basis_u.transpose(-1, -2), out1.visual_ortho.unsqueeze(-1))
        self.assertLess(float(residual.detach().abs().max()), 1e-4)

        grad_probe = torch.randn_like(out1.visual_ortho)
        (out1.visual_ortho * grad_probe).sum().backward()
        self.assertIsNone(tokens.grad)
        self.assertIsNotNone(fv.grad)
        # Visual gradient must lie strictly in the orthogonal complement of U(x).
        grad_in_nuis = torch.bmm(out1.basis_u.transpose(-1, -2), fv.grad.unsqueeze(-1))
        self.assertLess(float(grad_in_nuis.detach().abs().max()), 1e-4)

        # With detach_tokens=False, tokens receive gradient after step 1 moves W_O off 0.
        projector_e2e = NuisanceSubspaceProjector(
            b0,
            NuisanceSubspaceProjectorConfig(
                feature_dim=16,
                rank=4,
                mode="adaptive",
                attn_dim=8,
                num_heads=2,
                dropout=0.0,
                detach_tokens=False,
            ),
        )
        with torch.no_grad():
            projector_e2e.basis_maker.out_proj.weight.fill_(0.05)
        fv2 = torch.randn(3, 16, requires_grad=True)
        tokens2 = torch.randn(3, 9, 16, requires_grad=True)
        out_e2e = projector_e2e(fv2, tokens2, strength=1.0)
        out_e2e.visual_ortho.square().sum().backward()
        self.assertIsNotNone(tokens2.grad)
        self.assertGreater(float(tokens2.grad.abs().sum()), 0.0)

    def test_static_mode_has_zero_parameters_and_project_text_is_orthogonal(self):
        torch.manual_seed(4)
        q, _ = torch.linalg.qr(torch.randn(16, 4), mode="reduced")
        b0 = q.transpose(0, 1)
        projector = NuisanceSubspaceProjector(
            b0,
            NuisanceSubspaceProjectorConfig(feature_dim=16, rank=4, mode="static"),
        )
        self.assertEqual(list(projector.parameters()), [])
        fv = torch.randn(2, 16)
        out = projector(fv, None, strength=1.0)
        residual = torch.bmm(out.basis_u.transpose(-1, -2), out.visual_ortho.unsqueeze(-1))
        self.assertLess(float(residual.abs().max()), 1e-5)

        text = l2_normalize(torch.randn(5, 16))
        t_perp = projector.project_text(text)
        self.assertTrue(torch.allclose(t_perp.norm(dim=-1), torch.ones(5), atol=1e-5))
        self.assertLess(float((t_perp @ b0.T).abs().max()), 1e-5)

    def test_ortho_strength_schedule_matches_beta_schedule_semantics(self):
        sched = OrthoStrengthSchedule(max_strength=1.0, warmup_epochs=2, first_epoch=61)
        self.assertAlmostEqual(sched.effective_strength(1), 0.0)
        self.assertAlmostEqual(sched.effective_strength(2), 0.5)
        self.assertAlmostEqual(sched.effective_strength(3), 1.0)
        self.assertAlmostEqual(sched.effective_strength(14), 1.0)

        no_warm = OrthoStrengthSchedule(max_strength=0.8, warmup_epochs=0, first_epoch=1)
        self.assertAlmostEqual(no_warm.effective_strength(1), 0.8)


class RawVisualPrototypeBankTest(unittest.TestCase):
    def test_zero_conflict_optimum_for_multi_camera_identities(self):
        # 2 identities across 3 cameras each; construct exact orthogonal bio + nuisance space.
        dim = 12
        counts = torch.tensor([6, 6], dtype=torch.long)
        pair_counts = torch.tensor([[2, 2, 2], [2, 2, 2]], dtype=torch.long)
        bank = RawVisualPrototypeBank(counts, pair_counts, feature_dim=dim)

        # Identity 0: biometric axis e_0; cameras shift along e_4, e_5, e_6.
        v0 = l2_normalize(
            torch.tensor(
                [
                    [1.0, 0, 0, 0, 0.8, 0.0, 0.0, 0, 0, 0, 0, 0],
                    [1.0, 0, 0, 0, -0.4, 0.7, 0.0, 0, 0, 0, 0, 0],
                    [1.0, 0, 0, 0, -0.4, -0.7, 0.0, 0, 0, 0, 0, 0],
                ]
            )
        )
        pids = torch.tensor([0, 0, 0], dtype=torch.long)
        cams = torch.tensor([0, 1, 2], dtype=torch.long)
        bank.update(v0, pids, cams)

        # Ideal nuisance basis spans e_4, e_5 (rank 2), strictly orthogonal to mu_0 = e_0!
        u_ideal = torch.zeros(3, dim, 2)
        u_ideal[:, 4, 0] = 1.0
        u_ideal[:, 5, 1] = 1.0
        prior = torch.zeros(2, dim)
        prior[0, 4] = 1.0
        prior[1, 5] = 1.0

        geo = bank.geometry_loss(
            u_ideal, pids, cams, prior_basis=prior, delta_weight=1.0, bio_weight=1.0, prior_weight=0.1
        )
        self.assertAlmostEqual(float(geo.delta_coverage), 1.0)
        self.assertLess(float(geo.delta), 1e-6)
        self.assertLess(float(geo.bio), 1e-6)
        self.assertLess(float(geo.prior), 1e-6)

    def test_single_camera_and_identical_camera_degeneration_never_nan(self):
        counts = torch.tensor([4, 4], dtype=torch.long)
        pair_counts = torch.tensor([[4, 0], [2, 2]], dtype=torch.long)
        bank = RawVisualPrototypeBank(counts, pair_counts, feature_dim=8)
        same_vec = l2_normalize(torch.ones(2, 8))
        bank.update(same_vec, torch.tensor([0, 1]), torch.tensor([0, 0]))
        bank.update(same_vec[:1], torch.tensor([1]), torch.tensor([1]))

        u = cholesky_orthonormalize(torch.randn(2, 2, 8).requires_grad_(True))
        prior = cholesky_orthonormalize(torch.randn(2, 8)).transpose(0, 1)
        geo = bank.geometry_loss(
            u,
            torch.tensor([0, 1]),
            torch.tensor([0, 0]),
            prior_basis=prior,
        )
        self.assertEqual(float(geo.delta_coverage), 0.0)
        self.assertEqual(float(geo.delta.detach()), 0.0)
        self.assertTrue(bool(torch.isfinite(geo.total)))
        geo.total.backward()

    def test_fp16_window_rollback_restores_exact_state(self):
        counts = torch.tensor([4, 4], dtype=torch.long)
        pair_counts = torch.tensor([[2, 2], [2, 2]], dtype=torch.long)
        bank = RawVisualPrototypeBank(counts, pair_counts, feature_dim=8)
        bank.update(torch.randn(2, 8), torch.tensor([0, 1]), torch.tensor([0, 1]))
        before_local = bank.raw_local_centers.clone()
        before_init = bank.raw_local_initialized.clone()
        before_global = bank.raw_global_centers.clone()

        bank.begin_update_window()
        bank.update(torch.randn(2, 8), torch.tensor([0, 1]), torch.tensor([1, 0]))
        self.assertFalse(torch.equal(bank.raw_local_initialized, before_init))
        bank.rollback_update_window()

        self.assertTrue(torch.equal(bank.raw_local_centers, before_local))
        self.assertTrue(torch.equal(bank.raw_local_initialized, before_init))
        self.assertTrue(torch.equal(bank.raw_global_centers, before_global))


class EndToEndOrthoJobTest(unittest.TestCase):
    def test_stage2_loss_routing_and_retrieval_isolation(self):
        siglip = _tiny_fixed_siglip(hidden_size=16)
        tokenizer = _TinyFixedSiglipTokenizer()
        image_encoder = TransformersSiglip2ImageEncoder(siglip)
        text_encoder = TransformersSiglip2TextEncoder(
            siglip,
            context_length=2,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            left_padding=False,
            include_bos_token=False,
            mask_padding=False,
        )
        prior_basis = build_nuisance_prior_basis(
            text_encoder, tokenizer, rank=4, preset="unified"
        )
        projector = NuisanceSubspaceProjector(
            prior_basis,
            NuisanceSubspaceProjectorConfig(
                feature_dim=16, rank=4, attn_dim=8, num_heads=2, project_text=True
            ),
        )
        prompt_bank = PromptBank(PromptConfig(num_cameras=3, num_train_ids=2, context_length=2, embedding_dim=16))
        model = T2CReIDModel(
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            prompt_bank=prompt_bank,
            beta=0.1,
            nuisance_projector=projector,
        )

        # Stage-1 must completely bypass orthogonal projection.
        images = torch.randn(4, 3, 16, 16)
        cams = torch.tensor([0, 1, 0, 2], dtype=torch.long)
        pids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        s1 = model.forward_stage1(images, cams, pids)
        expected_raw = l2_normalize(image_encoder(images, cams))
        self.assertTrue(torch.allclose(s1["visual"], expected_raw, atol=1e-6))

        # Stage-2 exposes visual_ortho & ortho_basis_u while keeping visual=l2n(visual_raw).
        counts = torch.tensor([2, 2], dtype=torch.long)
        pair_counts = torch.tensor([[1, 1, 0], [1, 0, 1]], dtype=torch.long)
        raw_bank = RawVisualPrototypeBank(counts, pair_counts, feature_dim=16)
        tfc_bank = CameraAwareTFCBank(counts, pair_counts, feature_dim=16, head_momentum=0.5)
        classifier = torch.nn.Linear(16, 2, bias=False)
        anchors = l2_normalize(torch.randn(2, 16))

        breakdown = stage2_loss_breakdown(
            model,
            TrainingBatch(images=images, camera_ids=cams, person_ids=pids),
            Stage2LossInputs(
                classifier=classifier,
                tfc_bank=tfc_bank,
                anchors=anchors,
                config=Stage2LossConfig(
                    tfc_weight=0.3,
                    ortho_loss_weight=0.5,
                    ortho_delta_weight=1.0,
                    ortho_bio_weight=1.0,
                    ortho_prior_weight=0.1,
                ),
                raw_prototype_bank=raw_bank,
            ),
        )
        self.assertGreater(float(breakdown.ortho_delta_coverage), 0.0)
        self.assertTrue(bool(torch.isfinite(breakdown.total)))
        breakdown.total.backward()
        self.assertIsNotNone(projector.basis_maker.out_proj.weight.grad)

        # Retrieval text is orthogonal to B_0 and matches cached path bitwise.
        model.eval()
        with torch.no_grad():
            t_online = model.encode_inference_text(cams)
            self.assertLess(float((t_online @ prior_basis.T).abs().max()), 1e-5)
            cache = model.encode_inference_text(torch.arange(3))
            model.set_inference_text_cache(cache)
            t_cached = model.encode_inference_text(cams)
            self.assertTrue(torch.allclose(t_online, t_cached, atol=1e-6))

    def test_preset_composition_and_default_zero_diff(self):
        default_cfg = compose_training_config()
        self.assertEqual(default_cfg.ortho_nuisance_rank, 0)

        best_cfg = compose_training_config(["dataset=prcc_best"])
        self.assertEqual(best_cfg.ortho_nuisance_rank, 0)

        ortho_cfg = compose_training_config(["dataset=prcc_ortho_tfc"])
        self.assertEqual(ortho_cfg.ortho_nuisance_rank, 32)
        self.assertEqual(ortho_cfg.ortho_mode, "spectral_post")
        self.assertEqual(ortho_cfg.ortho_prior_rank, 48)
        self.assertEqual(ortho_cfg.ortho_prior_preset, "unified")
        self.assertTrue(ortho_cfg.ortho_project_text)
        self.assertAlmostEqual(ortho_cfg.tfc_weight, 0.3)
        self.assertEqual(ortho_cfg.tfc_cross_camera_weighting, "inverse_hard")
        self.assertEqual(ortho_cfg.tfc_cross_modal_mode, "infonce")

    def test_two_stage_init_stage1_resume_ema_and_probe_wise_ft(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_prcc_fixture(Path(tmp) / "prcc")
            s1_dir = Path(tmp) / "s1"
            ortho_dir = Path(tmp) / "ortho"

            # 1. Build a baseline (ortho_nuisance_rank=0) Stage-1 checkpoint.
            s1_cfg = compose_training_config(
                [
                    "dataset=prcc",
                    f"data_root={root}",
                    "validation_holdout_ids=0",
                    "validation_interval=1",
                    "device=cpu",
                    "precision=fp32",
                    "data_backend=python",
                    "evaluation_backend=python",
                    "num_workers=0",
                    "image_height=16",
                    "image_width=16",
                    "batch_size=4",
                    "eval_batch_size=4",
                    "num_instances=2",
                    "context_length=2",
                    "stage1_epochs=1",
                    "epochs=1",
                    "tfc_weight=0.0",
                    "gradient_checkpointing=false",
                    f"checkpoint_dir={s1_dir}",
                ]
            )
            loader = _tiny_fixed_loader(hidden_size=16, image_size=16, patch_size=4)
            s1_job = build_training_job(s1_cfg, siglip2_loader=loader)
            self.assertNotIn("ortho_nuisance_rank", s1_job.stage2.checkpoint_metadata)
            self.assertIsNone(s1_job.stage2.model.retrieval_model.nuisance_projector)
            self.assertIsNone(s1_job.stage2.model.raw_prototype_bank)

            # Save stage1_last.pth cleanly via training loop.
            from t2c_reid.loops import TrainingLoopConfig, run_training_loop

            run_training_loop(
                model=s1_job.stage1.model,
                optimizer=s1_job.stage1.optimizer,
                config=TrainingLoopConfig(
                    total_epochs=1,
                    validation_interval=10**9,
                    checkpoint_dir=s1_dir,
                    checkpoint_prefix="stage1",
                    stage="stage1",
                    validate_final_epoch=False,
                ),
                train_one_epoch=s1_job.stage1.train_one_epoch,
                validate=s1_job.stage1.validate,
                progress_factory=lambda it, **_: it,
                checkpoint_metadata=s1_job.stage1.checkpoint_metadata,
                auxiliary_state=s1_job.stage1.auxiliary_state,
            )
            s1_ckpt = s1_dir / "stage1_last.pth"
            self.assertTrue(s1_ckpt.exists())

            # 2. Initialize an ortho + TFC v3 + EMA Stage-2 run directly from baseline Stage-1.
            ortho_cfg = compose_training_config(
                [
                    "dataset=prcc",
                    f"data_root={root}",
                    "validation_holdout_ids=0",
                    "validation_interval=2",
                    "device=cpu",
                    "precision=fp32",
                    "data_backend=python",
                    "evaluation_backend=python",
                    "num_workers=0",
                    "image_height=16",
                    "image_width=16",
                    "batch_size=4",
                    "eval_batch_size=4",
                    "num_instances=2",
                    "context_length=2",
                    "stage1_epochs=1",
                    "epochs=2",
                    f"init_stage1_checkpoint={s1_ckpt}",
                    "freeze_prompt_bank_stage2=true",
                    "model_ema_decay=0.9",
                    "ortho_nuisance_rank=4",
                    "ortho_mode=adaptive",
                    "ortho_attn_dim=8",
                    "ortho_num_heads=2",
                    "ortho_warmup_epochs=1",
                    "ortho_loss_weight=0.5",
                    "tfc_weight=0.3",
                    "tfc_local_weight=0.0",
                    "tfc_use_camera_groups=true",
                    "tfc_global_exclude_self_camera=true",
                    "tfc_cross_camera_weighting=inverse_hard",
                    "tfc_cross_modal_mode=infonce",
                    "gradient_checkpointing=false",
                    f"checkpoint_dir={ortho_dir}",
                ]
            )
            ortho_job = build_training_job(ortho_cfg, siglip2_loader=loader)
            # Verify Stage-1 optimizer excludes basis_maker while Stage-2 includes it.
            s1_param_ids = {
                id(p) for g in ortho_job.stage1.optimizer.param_groups for p in g["params"]
            }
            s2_param_ids = {
                id(p) for g in ortho_job.stage2.optimizer.param_groups for p in g["params"]
            }
            bm_param_ids = {
                id(p)
                for p in ortho_job.stage2.model.retrieval_model.nuisance_projector.parameters()
            }
            self.assertTrue(bm_param_ids)
            self.assertTrue(bm_param_ids.isdisjoint(s1_param_ids))
            self.assertTrue(bm_param_ids.issubset(s2_param_ids))

            from scripts.train import _load_init_stage1_state, _restore_stage1_prompt_bank

            _restore_stage1_prompt_bank(
                ortho_job.stage2, _load_init_stage1_state(s1_ckpt), ortho_cfg
            )
            result = run_training_loop(
                model=ortho_job.stage2.model,
                optimizer=ortho_job.stage2.optimizer,
                config=TrainingLoopConfig(
                    total_epochs=2,
                    validation_interval=2,
                    first_epoch=2,
                    checkpoint_dir=ortho_dir,
                    stage="stage2",
                ),
                train_one_epoch=ortho_job.stage2.train_one_epoch,
                validate=ortho_job.stage2.validate,
                progress_factory=lambda it, **_: it,
                checkpoint_metadata=ortho_job.stage2.checkpoint_metadata,
                auxiliary_state=ortho_job.stage2.auxiliary_state,
            )
            last_ckpt = ortho_dir / "last.pth"
            self.assertTrue(last_ckpt.exists())
            saved = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(saved["checkpoint_metadata"]["ortho_nuisance_rank"], 4)

            # 3. Verify resume rejects mismatched ortho_nuisance_rank.
            from scripts.train import _validate_checkpoint_metadata

            bad_cfg = compose_training_config(
                [
                    "dataset=prcc",
                    f"data_root={root}",
                    "validation_holdout_ids=0",
                    "validation_interval=2",
                    "device=cpu",
                    "precision=fp32",
                    "data_backend=python",
                    "evaluation_backend=python",
                    "num_workers=0",
                    "image_height=16",
                    "image_width=16",
                    "batch_size=4",
                    "eval_batch_size=4",
                    "num_instances=2",
                    "context_length=2",
                    "stage1_epochs=1",
                    "epochs=2",
                    "freeze_prompt_bank_stage2=true",
                    "model_ema_decay=0.9",
                    "ortho_nuisance_rank=6",
                    "ortho_attn_dim=8",
                    "ortho_num_heads=2",
                    "ortho_warmup_epochs=1",
                    "ortho_loss_weight=0.5",
                    "tfc_weight=0.3",
                    "tfc_local_weight=0.0",
                    "tfc_use_camera_groups=true",
                    "tfc_global_exclude_self_camera=true",
                    "tfc_cross_camera_weighting=inverse_hard",
                    "tfc_cross_modal_mode=infonce",
                    "gradient_checkpointing=false",
                ]
            )
            bad_job = build_training_job(bad_cfg, siglip2_loader=loader)
            with self.assertRaisesRegex(ValueError, "ortho_nuisance_rank"):
                _validate_checkpoint_metadata(bad_job.stage2.checkpoint_metadata, saved)

            # 4. Verify probe_wise_ft.py --alphas 0.0 reproduces exact final EMA mAP!
            probe = probe_wise_ft(
                checkpoint_path=last_ckpt,
                data_root=root,
                alphas=(0.0,),
                use_ema=True,
                precision_name="fp32",
                device_name="cpu",
                eval_batch_size=4,
                num_workers=0,
                data_backend="python",
                evaluation_backend="python",
                siglip2_loader=loader,
            )
            probed_map = probe["results"][0]["mAP"]
            expected_map = float(saved["metrics"]["mAP"])
            self.assertAlmostEqual(probed_map, expected_map, places=6)

    def test_spectral_covariances_and_projector_cache_invalidation(self):
        torch.manual_seed(11)
        dim, rank = 16, 4
        # Build synthetic prototype bank with 3 IDs x 3 cameras.
        counts = torch.tensor([6, 6, 6], dtype=torch.long)
        pair_counts = torch.full((3, 3), 2, dtype=torch.long)
        bank = RawVisualPrototypeBank(counts, pair_counts, feature_dim=dim)

        # Single camera populated -> coverage 0.
        bank.update(
            torch.randn(3, dim),
            torch.tensor([0, 1, 2], dtype=torch.long),
            torch.tensor([0, 0, 0], dtype=torch.long),
        )
        d0, m0, cov0 = bank.spectral_covariances()
        self.assertEqual(cov0, 0.0)
        self.assertTrue(torch.all(d0 == 0.0))
        self.assertTrue(torch.all(m0 == 0.0))

        # Populate remaining cameras with a shared nuisance direction e0, e1.
        bio = l2_normalize(torch.randn(3, dim))
        nuis = torch.zeros(3, dim)
        nuis[0, 0] = 1.0
        nuis[1, 1] = 1.0
        nuis[2, 0] = -1.0
        for cid in range(3):
            feats = bio + 0.5 * nuis[cid].unsqueeze(0)
            bank.update(
                feats,
                torch.tensor([0, 1, 2], dtype=torch.long),
                torch.full((3,), cid, dtype=torch.long),
            )
        delta_cov, bio_cov, coverage = bank.spectral_covariances()
        self.assertAlmostEqual(coverage, 1.0, places=6)
        self.assertAlmostEqual(float(delta_cov.trace().item()), 1.0, places=5)
        self.assertAlmostEqual(float(bio_cov.trace().item()), 1.0, places=5)
        self.assertTrue(torch.allclose(delta_cov, delta_cov.T, atol=1e-6))
        self.assertTrue(torch.allclose(bio_cov, bio_cov.T, atol=1e-6))

        # Build spectral projector with zero trainable parameters.
        q_full, _ = torch.linalg.qr(torch.randn(dim, 8), mode="reduced")
        prior_full = q_full.T.contiguous()
        prior_cov = build_nuisance_prior_covariance(prior_full)
        self.assertAlmostEqual(float(prior_cov.trace().item()), 1.0, places=5)
        projector = NuisanceSubspaceProjector(
            prior_full[:rank],
            NuisanceSubspaceProjectorConfig(
                feature_dim=dim,
                rank=rank,
                mode=ORTHO_MODE_SPECTRAL,
                spectral_momentum=0.5,
            ),
            prior_cov=prior_cov,
        )
        self.assertEqual(list(projector.parameters()), [])

        u_before = projector.spectral_basis().clone()
        self.assertTrue(
            torch.allclose(u_before.T @ u_before, torch.eye(rank), atol=1e-5)
        )
        updated = projector.update_spectral_covariance(
            delta_cov, bio_cov, coverage=coverage, delta_weight=1.0, bio_weight=0.0, prior_weight=0.5
        )
        self.assertTrue(updated)
        u_after = projector.spectral_basis().clone()
        self.assertFalse(torch.allclose(u_before, u_after, atol=1e-4))
        self.assertTrue(
            torch.allclose(u_after.T @ u_after, torch.eye(rank), atol=1e-5)
        )

        # Simulate ModelEma.apply_to in-place buffer copy -> cache must invalidate automatically!
        saved_cov = projector.nuisance_cov.clone()
        with torch.no_grad():
            projector.nuisance_cov.copy_(prior_cov)
        u_ema = projector.spectral_basis()
        expected_prior_u = spectral_top_eigenvectors(prior_cov, rank)
        self.assertTrue(
            torch.allclose(u_ema @ u_ema.T, expected_prior_u @ expected_prior_u.T, atol=1e-5)
        )
        with torch.no_grad():
            projector.nuisance_cov.copy_(saved_cov)
        u_restored = projector.spectral_basis()
        self.assertTrue(
            torch.allclose(u_restored @ u_restored.T, u_after @ u_after.T, atol=1e-5)
        )

        # Project text uses current spectral basis and respects strength.
        text = l2_normalize(torch.randn(5, dim))
        t_zero = projector.project_text(text, strength=0.0)
        self.assertTrue(torch.allclose(t_zero, text, atol=1e-6))
        t_full = projector.project_text(text, strength=1.0)
        self.assertLess(float((t_full @ u_after).abs().max().item()), 1e-5)

    def test_adaptive_detach_projection_blocks_reid_gradient_into_basis_maker(self):
        torch.manual_seed(17)
        dim, rank = 16, 4
        q, _ = torch.linalg.qr(torch.randn(dim, rank), mode="reduced")
        projector = NuisanceSubspaceProjector(
            q.T.contiguous(),
            NuisanceSubspaceProjectorConfig(
                feature_dim=dim,
                rank=rank,
                mode="adaptive",
                attn_dim=8,
                num_heads=2,
                detach_tokens=True,
                detach_projection=True,
            ),
        )
        # Perturb zero-init weights slightly so basis_maker has non-trivial Jacobian.
        with torch.no_grad():
            projector.basis_maker.out_proj.weight.fill_(0.05)
        fv = torch.randn(4, dim, requires_grad=True)
        tokens = torch.randn(4, 6, dim)
        out = projector(fv, tokens, strength=1.0)

        # Loss on visual_ortho ONLY -> fv gets projected gradient, basis_maker gets None!
        (out.visual_ortho.pow(2).sum()).backward()
        self.assertIsNotNone(fv.grad)
        for p in projector.basis_maker.parameters():
            self.assertIsNone(p.grad)

        # Loss on basis_u directly -> basis_maker DOES receive geometry gradients!
        fv2 = torch.randn(4, dim, requires_grad=True)
        out2 = projector(fv2, tokens, strength=1.0)
        projector.prior_loss(out2.basis_u).backward()
        has_grad = any(
            p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
            for p in projector.basis_maker.parameters()
        )
        self.assertTrue(has_grad)

    def test_spectral_two_stage_ema_and_probe_wise_ft_exact_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_prcc_fixture(Path(tmp) / "prcc")
            s1_dir = Path(tmp) / "s1"
            spec_dir = Path(tmp) / "spec"
            loader = _tiny_fixed_loader(hidden_size=16, image_size=16, patch_size=4)

            s1_cfg = compose_training_config(
                [
                    "dataset=prcc",
                    f"data_root={root}",
                    "validation_holdout_ids=0",
                    "validation_interval=1",
                    "device=cpu",
                    "precision=fp32",
                    "data_backend=python",
                    "evaluation_backend=python",
                    "num_workers=0",
                    "image_height=16",
                    "image_width=16",
                    "batch_size=4",
                    "eval_batch_size=4",
                    "num_instances=2",
                    "context_length=2",
                    "stage1_epochs=1",
                    "epochs=1",
                    "gradient_checkpointing=false",
                    f"checkpoint_dir={s1_dir}",
                ]
            )
            s1_job = build_training_job(s1_cfg, siglip2_loader=loader)
            from t2c_reid.loops import TrainingLoopConfig, run_training_loop

            run_training_loop(
                model=s1_job.stage1.model,
                optimizer=s1_job.stage1.optimizer,
                config=TrainingLoopConfig(
                    total_epochs=1,
                    validation_interval=99,
                    first_epoch=1,
                    checkpoint_dir=s1_dir,
                    checkpoint_prefix="stage1",
                    stage="stage1",
                    validate_final_epoch=False,
                ),
                train_one_epoch=s1_job.stage1.train_one_epoch,
                validate=s1_job.stage1.validate,
                progress_factory=lambda it, **_: it,
                checkpoint_metadata=s1_job.stage1.checkpoint_metadata,
                auxiliary_state=s1_job.stage1.auxiliary_state,
            )
            s1_ckpt = s1_dir / "stage1_last.pth"

            spec_cfg = compose_training_config(
                [
                    "dataset=prcc",
                    f"data_root={root}",
                    "validation_holdout_ids=0",
                    "validation_interval=2",
                    "device=cpu",
                    "precision=fp32",
                    "data_backend=python",
                    "evaluation_backend=python",
                    "num_workers=0",
                    "image_height=16",
                    "image_width=16",
                    "batch_size=4",
                    "eval_batch_size=4",
                    "num_instances=2",
                    "context_length=2",
                    "stage1_epochs=1",
                    "epochs=2",
                    f"init_stage1_checkpoint={s1_ckpt}",
                    "freeze_prompt_bank_stage2=true",
                    "model_ema_decay=0.9",
                    "ortho_nuisance_rank=4",
                    "ortho_mode=spectral",
                    "ortho_prior_rank=8",
                    "ortho_warmup_epochs=1",
                    "ortho_loss_weight=0.0",
                    "ortho_delta_weight=1.0",
                    "ortho_bio_weight=0.0",
                    "ortho_prior_weight=1.0",
                    "ortho_spectral_momentum=0.5",
                    "ortho_spectral_update_interval=1",
                    "tfc_weight=0.3",
                    "tfc_local_weight=0.0",
                    "tfc_use_camera_groups=true",
                    "tfc_global_exclude_self_camera=true",
                    "tfc_cross_camera_weighting=inverse_hard",
                    "tfc_cross_modal_mode=infonce",
                    "gradient_checkpointing=false",
                    f"checkpoint_dir={spec_dir}",
                ]
            )
            spec_job = build_training_job(spec_cfg, siglip2_loader=loader)
            projector = spec_job.stage2.model.retrieval_model.nuisance_projector
            self.assertEqual(projector.mode, ORTHO_MODE_SPECTRAL)
            self.assertEqual(list(projector.parameters()), [])
            self.assertIsNotNone(spec_job.stage2.model.raw_prototype_bank)

            from scripts.train import _load_init_stage1_state, _restore_stage1_prompt_bank

            _restore_stage1_prompt_bank(
                spec_job.stage2, _load_init_stage1_state(s1_ckpt), spec_cfg
            )
            initial_cov = projector.nuisance_cov.clone()
            run_training_loop(
                model=spec_job.stage2.model,
                optimizer=spec_job.stage2.optimizer,
                config=TrainingLoopConfig(
                    total_epochs=2,
                    validation_interval=2,
                    first_epoch=2,
                    checkpoint_dir=spec_dir,
                    stage="stage2",
                ),
                train_one_epoch=spec_job.stage2.train_one_epoch,
                validate=spec_job.stage2.validate,
                progress_factory=lambda it, **_: it,
                checkpoint_metadata=spec_job.stage2.checkpoint_metadata,
                auxiliary_state=spec_job.stage2.auxiliary_state,
            )
            # Spectral nuisance_cov must have evolved beyond initial prior_cov.
            self.assertFalse(torch.allclose(projector.nuisance_cov, initial_cov, atol=1e-6))

            last_ckpt = spec_dir / "last.pth"
            saved = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(saved["checkpoint_metadata"]["ortho_mode"], "spectral")
            self.assertEqual(saved["checkpoint_metadata"]["ortho_prior_rank"], 8)

            # probe_wise_ft --alphas 0.0 must reproduce exact saved EMA mAP!
            probe = probe_wise_ft(
                checkpoint_path=last_ckpt,
                data_root=root,
                alphas=(0.0,),
                use_ema=True,
                precision_name="fp32",
                device_name="cpu",
                eval_batch_size=4,
                num_workers=0,
                data_backend="python",
                evaluation_backend="python",
                siglip2_loader=loader,
            )
            probed_map = probe["results"][0]["mAP"]
            expected_map = float(saved["metrics"]["mAP"])
            self.assertAlmostEqual(probed_map, expected_map, places=6)

    def test_spectral_post_calibration_pre_ortho_extra_and_probe_wise_ft_parity(self):
        from t2c_reid.ortho import (
            ORTHO_MODE_SPECTRAL_POST,
            compute_spectral_covariances_from_features,
        )

        # 1. Verify compute_spectral_covariances_from_features properties.
        torch.manual_seed(29)
        feats = torch.randn(18, 16)
        pids = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
        cams = torch.tensor([0, 0, 1, 1, 2, 2] * 3)
        d_cov, m_cov, cov = compute_spectral_covariances_from_features(feats, pids, cams)
        self.assertAlmostEqual(cov, 1.0, places=6)
        self.assertAlmostEqual(float(d_cov.trace().item()), 1.0, places=5)
        self.assertAlmostEqual(float(m_cov.trace().item()), 1.0, places=5)
        self.assertTrue(torch.allclose(d_cov, d_cov.T, atol=1e-6))

        # 2. Full Stage-2A + Stage-2B spectral_post training, EMA sync, and probe_wise_ft parity.
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_prcc_fixture(Path(tmp) / "prcc")
            s1_dir = Path(tmp) / "s1"
            post_dir = Path(tmp) / "post"
            loader = _tiny_fixed_loader(hidden_size=16, image_size=16, patch_size=4)

            s1_cfg = compose_training_config(
                [
                    "dataset=prcc",
                    f"data_root={root}",
                    "validation_holdout_ids=0",
                    "validation_interval=1",
                    "device=cpu",
                    "precision=fp32",
                    "data_backend=python",
                    "evaluation_backend=python",
                    "num_workers=0",
                    "image_height=16",
                    "image_width=16",
                    "batch_size=4",
                    "eval_batch_size=4",
                    "num_instances=2",
                    "context_length=2",
                    "stage1_epochs=1",
                    "epochs=1",
                    "gradient_checkpointing=false",
                    f"checkpoint_dir={s1_dir}",
                ]
            )
            s1_job = build_training_job(s1_cfg, siglip2_loader=loader)
            from t2c_reid.loops import TrainingLoopConfig, run_training_loop

            run_training_loop(
                model=s1_job.stage1.model,
                optimizer=s1_job.stage1.optimizer,
                config=TrainingLoopConfig(
                    total_epochs=1,
                    validation_interval=99,
                    first_epoch=1,
                    checkpoint_dir=s1_dir,
                    checkpoint_prefix="stage1",
                    stage="stage1",
                    validate_final_epoch=False,
                ),
                train_one_epoch=s1_job.stage1.train_one_epoch,
                validate=s1_job.stage1.validate,
                progress_factory=lambda it, **_: it,
                checkpoint_metadata=s1_job.stage1.checkpoint_metadata,
                auxiliary_state=s1_job.stage1.auxiliary_state,
            )
            s1_ckpt = s1_dir / "stage1_last.pth"

            post_cfg = compose_training_config(
                [
                    "dataset=prcc",
                    f"data_root={root}",
                    "validation_holdout_ids=0",
                    "validation_interval=2",
                    "device=cpu",
                    "precision=fp32",
                    "data_backend=python",
                    "evaluation_backend=python",
                    "num_workers=0",
                    "image_height=16",
                    "image_width=16",
                    "batch_size=4",
                    "eval_batch_size=4",
                    "num_instances=2",
                    "context_length=2",
                    "stage1_epochs=1",
                    "epochs=2",
                    f"init_stage1_checkpoint={s1_ckpt}",
                    "freeze_prompt_bank_stage2=true",
                    "model_ema_decay=0.9",
                    "ortho_nuisance_rank=4",
                    "ortho_mode=spectral_post",
                    "ortho_prior_rank=8",
                    "ortho_loss_weight=0.0",
                    "ortho_delta_weight=1.0",
                    "ortho_bio_weight=0.0",
                    "ortho_prior_weight=1.0",
                    "tfc_weight=0.3",
                    "tfc_local_weight=0.0",
                    "tfc_use_camera_groups=true",
                    "tfc_global_exclude_self_camera=true",
                    "tfc_cross_camera_weighting=inverse_hard",
                    "tfc_cross_modal_mode=infonce",
                    "gradient_checkpointing=false",
                    f"checkpoint_dir={post_dir}",
                ]
            )
            post_job = build_training_job(post_cfg, siglip2_loader=loader)
            projector = post_job.stage2.model.retrieval_model.nuisance_projector
            self.assertEqual(projector.mode, ORTHO_MODE_SPECTRAL_POST)
            self.assertEqual(list(projector.parameters()), [])
            self.assertIsNone(post_job.stage2.model.raw_prototype_bank)

            from scripts.train import _load_init_stage1_state, _restore_stage1_prompt_bank

            _restore_stage1_prompt_bank(
                post_job.stage2, _load_init_stage1_state(s1_ckpt), post_cfg
            )
            initial_cov = projector.nuisance_cov.clone()
            run_training_loop(
                model=post_job.stage2.model,
                optimizer=post_job.stage2.optimizer,
                config=TrainingLoopConfig(
                    total_epochs=2,
                    validation_interval=2,
                    first_epoch=2,
                    checkpoint_dir=post_dir,
                    stage="stage2",
                ),
                train_one_epoch=post_job.stage2.train_one_epoch,
                validate=post_job.stage2.validate,
                progress_factory=lambda it, **_: it,
                checkpoint_metadata=post_job.stage2.checkpoint_metadata,
                auxiliary_state=post_job.stage2.auxiliary_state,
            )
            self.assertFalse(torch.allclose(projector.nuisance_cov, initial_cov, atol=1e-6))
            self.assertEqual(post_job.stage2.model.retrieval_model.ortho_strength, 1.0)

            last_ckpt = post_dir / "last.pth"
            saved = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(saved["checkpoint_metadata"]["ortho_mode"], "spectral_post")
            self.assertEqual(saved["checkpoint_metadata"]["ortho_prior_rank"], 8)
            self.assertIn("pre_ortho_mAP", saved["metrics"]["extras"])
            self.assertIn("pre_ortho_rank_1", saved["metrics"]["extras"])

            probe = probe_wise_ft(
                checkpoint_path=last_ckpt,
                data_root=root,
                alphas=(0.0,),
                use_ema=True,
                precision_name="fp32",
                device_name="cpu",
                eval_batch_size=4,
                num_workers=0,
                data_backend="python",
                evaluation_backend="python",
                siglip2_loader=loader,
            )
            probed_map = probe["results"][0]["mAP"]
            expected_map = float(saved["metrics"]["mAP"])
            self.assertAlmostEqual(probed_map, expected_map, places=6)


if __name__ == "__main__":
    unittest.main()
