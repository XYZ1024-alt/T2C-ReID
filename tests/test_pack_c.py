"""Unit and integration tests for Pack C (torso color, MixStyle, WiSE-FT)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from transformers import SiglipConfig, SiglipModel

from scripts.experiments.probe_wise_ft import (
    interpolate_vision_state_dict,
    main as probe_wise_ft_main,
    probe_wise_ft,
)
from t2c_reid.jobs.siglip2_reid import build_training_job
from t2c_reid.loops import _checkpoint_payload
from t2c_reid.regularization import attach_vision_mixstyle
from t2c_reid.transforms import Siglip2TrainImageTransform
from tests.test_siglip2_reid_job import (
    TrainBatchReporterRecorder,
    _build_market_fixture,
    _build_prcc_fixture,
    _build_tiny_fixed_siglip2,
    _load_tiny_fixed_siglip2,
    _training_config,
)


def _tiny_vision_model(num_layers: int = 3, hidden_size: int = 8) -> torch.nn.Module:
    model = SiglipModel(
        SiglipConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": hidden_size,
                "intermediate_size": hidden_size * 2,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 16,
                "pad_token_id": 0,
                "bos_token_id": 2,
                "eos_token_id": 1,
                "projection_size": hidden_size,
            },
            vision_config={
                "hidden_size": hidden_size,
                "intermediate_size": hidden_size * 2,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 2,
                "image_size": 16,
                "patch_size": 2,
            },
        )
    )
    return model.vision_model


class _RecordingLayer(torch.nn.Module):
    def __init__(self, *, tuple_output: bool = False):
        super().__init__()
        self.tuple_output = tuple_output

    def forward(self, x: torch.Tensor):
        return (x, "aux") if self.tuple_output else x


class _DummyVisionModel(torch.nn.Module):
    def __init__(self, num_layers: int = 3, *, tuple_output: bool = False):
        super().__init__()
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList(
            [_RecordingLayer(tuple_output=tuple_output) for _ in range(num_layers)]
        )


class VisionMixStyleTest(unittest.TestCase):
    def test_validation_rejects_invalid_arguments(self):
        vision = _DummyVisionModel(num_layers=3)
        with self.assertRaisesRegex(ValueError, "layers"):
            attach_vision_mixstyle(vision, layers=[3], grid_size=(8, 4))
        with self.assertRaisesRegex(ValueError, "layers"):
            attach_vision_mixstyle(vision, layers=[-4], grid_size=(8, 4))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            attach_vision_mixstyle(vision, layers=[1, -2], grid_size=(8, 4))
        with self.assertRaisesRegex(ValueError, "layers"):
            attach_vision_mixstyle(vision, layers=[True], grid_size=(8, 4))  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "prob"):
            attach_vision_mixstyle(vision, layers=[0], prob=-0.1, grid_size=(8, 4))
        with self.assertRaisesRegex(ValueError, "prob"):
            attach_vision_mixstyle(vision, layers=[0], prob=1.1, grid_size=(8, 4))
        with self.assertRaisesRegex(ValueError, "alpha"):
            attach_vision_mixstyle(vision, layers=[0], alpha=0.0, grid_size=(8, 4))
        with self.assertRaisesRegex(ValueError, "y_range"):
            attach_vision_mixstyle(vision, layers=[0], y_range=(0.8, 0.2), grid_size=(8, 4))
        with self.assertRaisesRegex(ValueError, "empty patch-row band"):
            attach_vision_mixstyle(vision, layers=[0], y_range=(0.45, 0.51), grid_size=(4, 4))
        with self.assertRaisesRegex(ValueError, "grid_size"):
            attach_vision_mixstyle(vision, layers=[0], grid_size=(0, 4))

    def test_empty_layers_or_zero_prob_registers_no_hooks(self):
        vision = _DummyVisionModel(num_layers=3)
        self.assertEqual(attach_vision_mixstyle(vision, layers=[], grid_size=(8, 4)), [])
        self.assertEqual(
            attach_vision_mixstyle(vision, layers=[0, 1], prob=0.0, grid_size=(8, 4)), []
        )

    def test_head_and_feet_tokens_bitwise_untouched_and_non_self_mixing(self):
        # Grid H_p=10, W_p=2, D=4; y_range=(0.2, 0.8) -> rows [2, 8).
        for tuple_output in (False, True):
            with self.subTest(tuple_output=tuple_output):
                vision = _DummyVisionModel(num_layers=2, tuple_output=tuple_output)
                handles = attach_vision_mixstyle(
                    vision,
                    layers=[0],
                    prob=1.0,
                    alpha=0.5,
                    y_range=(0.2, 0.8),
                    grid_size=(10, 2),
                )
                try:
                    vision.train()
                    # Two samples with distinct channel means/stds so non-self mixing is unmistakable.
                    x = torch.zeros(2, 10, 2, 4)
                    x[0] = torch.linspace(-1.0, 1.0, 10 * 2 * 4).reshape(10, 2, 4) + 1.0
                    x[1] = torch.linspace(-2.0, 2.0, 10 * 2 * 4).reshape(10, 2, 4) + 20.0
                    flat = x.reshape(2, 20, 4)

                    torch.manual_seed(7)
                    raw_out = vision.encoder.layers[0](flat)
                    if tuple_output:
                        self.assertIsInstance(raw_out, tuple)
                        self.assertEqual(raw_out[1], "aux")
                        out = raw_out[0]
                    else:
                        out = raw_out
                    out_grid = out.reshape(2, 10, 2, 4)

                    # Head rows [0, 2) and feet rows [8, 10) must be 100% bitwise identical.
                    self.assertTrue(torch.equal(out_grid[:, :2], x[:, :2]))
                    self.assertTrue(torch.equal(out_grid[:, 8:], x[:, 8:]))
                    # Torso rows [2, 8) must have changed due to non-self mixing with the other sample.
                    self.assertFalse(torch.allclose(out_grid[0, 2:8], x[0, 2:8]))
                    self.assertFalse(torch.allclose(out_grid[1, 2:8], x[1, 2:8]))

                    # Batch size 1 is a bitwise no-op.
                    single_raw = vision.encoder.layers[0](flat[:1])
                    single_out = single_raw[0] if tuple_output else single_raw
                    self.assertTrue(torch.equal(single_out, flat[:1]))

                    # Eval mode is a bitwise no-op.
                    vision.eval()
                    eval_raw = vision.encoder.layers[0](flat)
                    eval_out = eval_raw[0] if tuple_output else eval_raw
                    self.assertTrue(torch.equal(eval_out, flat))
                finally:
                    for handle in handles:
                        handle.remove()

    def test_mixstyle_zero_state_dict_diff_bf16_autocast_and_gradient_checkpointing(self):
        vision = _tiny_vision_model(num_layers=3, hidden_size=8)
        before_keys = set(vision.state_dict().keys())
        vision.gradient_checkpointing_enable()
        handles = attach_vision_mixstyle(
            vision,
            layers=[0, 1],
            prob=1.0,
            alpha=0.1,
            y_range=(0.25, 0.85),
            grid_size=(8, 4),
        )
        try:
            self.assertEqual(set(vision.state_dict().keys()), before_keys)
            vision.train()
            images = torch.randn(4, 3, 16, 8, requires_grad=True)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                output = vision(pixel_values=images, interpolate_pos_encoding=True)
                loss = output.pooler_output.float().square().mean()
            loss.backward()
            self.assertIsNotNone(images.grad)
            self.assertTrue(bool(torch.isfinite(images.grad).all()))
            self.assertGreater(float(images.grad.abs().sum()), 0.0)
            for idx, layer in enumerate(vision.encoder.layers):
                grad_norm = sum(
                    float(p.grad.abs().sum())
                    for p in layer.parameters()
                    if p.grad is not None
                )
                self.assertGreater(grad_norm, 0.0, f"layer {idx} got zero gradient")
        finally:
            for handle in handles:
                handle.remove()

    def test_pack_c1_and_c2_wire_cleanly_into_training_job_without_breaking_schema3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_market_fixture(Path(tmp))
            args = _training_config(root)
            args.image_height = 16
            args.image_width = 8
            args.tfc_weight = 0.0
            args.clothes_color_jitter = [0.35, 0.35, 0.5, 0.4]
            args.clothes_grayscale_prob = 0.25
            args.clothes_color_y_range = [0.22, 0.90]
            args.vision_mixstyle_layers = [0, 1]
            args.vision_mixstyle_prob = 0.5
            args.vision_mixstyle_alpha = 0.1
            args.vision_mixstyle_y_range = [0.22, 0.90]

            captured_transforms: list[Siglip2TrainImageTransform] = []

            def _capture(*t_args, **t_kwargs):
                transform = Siglip2TrainImageTransform(*t_args, **t_kwargs)
                captured_transforms.append(transform)
                return transform

            with mock.patch(
                "t2c_reid.jobs.siglip2_reid.Siglip2TrainImageTransform",
                side_effect=_capture,
            ):
                job = build_training_job(args, siglip2_loader=_load_tiny_fixed_siglip2)

            self.assertEqual(len(captured_transforms), 1)
            native_cfg = captured_transforms[0].native_config
            self.assertEqual(native_cfg.clothes_color_jitter, (0.35, 0.35, 0.5, 0.4))
            self.assertEqual(native_cfg.clothes_grayscale_prob, 0.25)
            self.assertEqual(native_cfg.clothes_color_y_range, (0.22, 0.90))

            # Stage metadata logs all Pack C1 & C2 knobs; checkpoint_metadata omits
            # stateless augmentations/hooks so schema-3 resume remains backward-compatible.
            for key, expected in (
                ("clothes_color_jitter", [0.35, 0.35, 0.5, 0.4]),
                ("clothes_grayscale_prob", 0.25),
                ("clothes_color_y_range", [0.22, 0.90]),
                ("vision_mixstyle_layers", [0, 1]),
                ("vision_mixstyle_prob", 0.5),
                ("vision_mixstyle_alpha", 0.1),
                ("vision_mixstyle_y_range", [0.22, 0.90]),
            ):
                self.assertEqual(job.stage_metadata.get(key), expected)
                self.assertNotIn(key, job.checkpoint_metadata)

            metrics = job.train_one_epoch(1, TrainBatchReporterRecorder())
            self.assertTrue(bool(torch.isfinite(torch.tensor(metrics["loss"]))))
            val = job.validate(1)
            self.assertGreaterEqual(val.map, 0.0)


class WiseFtProbeTest(unittest.TestCase):
    def test_interpolate_vision_state_dict_exact_endpoints_and_blend(self):
        ft = {
            "weight": torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32),
            "position_ids": torch.tensor([[0, 1, 2]], dtype=torch.long),
        }
        pt = {
            "weight": torch.tensor([[10.0, 0.0], [2.0, 0.0]], dtype=torch.float32),
            "position_ids": torch.tensor([[9, 9, 9]], dtype=torch.long),
        }

        a0 = interpolate_vision_state_dict(ft, pt, 0.0)
        self.assertTrue(torch.equal(a0["weight"], ft["weight"]))
        self.assertTrue(torch.equal(a0["position_ids"], ft["position_ids"]))

        a1 = interpolate_vision_state_dict(ft, pt, 1.0)
        self.assertTrue(torch.equal(a1["weight"], pt["weight"]))
        self.assertTrue(torch.equal(a1["position_ids"], ft["position_ids"]))

        a25 = interpolate_vision_state_dict(ft, pt, 0.25)
        expected = 0.75 * ft["weight"] + 0.25 * pt["weight"]
        self.assertTrue(torch.allclose(a25["weight"], expected))
        self.assertTrue(torch.equal(a25["position_ids"], ft["position_ids"]))

        with self.assertRaisesRegex(ValueError, "alpha"):
            interpolate_vision_state_dict(ft, pt, -0.1)
        with self.assertRaisesRegex(ValueError, "alpha"):
            interpolate_vision_state_dict(ft, pt, 1.1)
        with self.assertRaisesRegex(ValueError, "key mismatch"):
            interpolate_vision_state_dict(ft, {"weight": pt["weight"]}, 0.5)

    def test_probe_wise_ft_end_to_end_on_prcc_holdout_without_test_split(self):
        # Build a 5-ID PRCC holdout fixture with NO test split (2 holdout IDs so mAP is non-trivial).
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = _build_prcc_fixture(Path(tmp) / "prcc", with_test=False)
            train_dir = root / "rgb" / "train"
            for pid, cam_colors in (
                (4, {"A": (40, 180, 90), "B": (45, 175, 95), "C": (190, 60, 140)}),
                (5, {"A": (120, 40, 210), "B": (115, 45, 205), "C": (70, 200, 190)}),
            ):
                for camera, rgb in cam_colors.items():
                    for index in range(2):
                        img_path = train_dir / f"{pid:03d}" / f"{camera}_cropped_rgb{index:03d}.jpg"
                        img_path.parent.mkdir(parents=True, exist_ok=True)
                        Image.new("RGB", (4, 4), color=rgb).save(img_path)

            pretrained = _build_tiny_fixed_siglip2()
            pretrained_snapshot = {
                k: v.detach().clone() for k, v in pretrained.state_dict().items()
            }

            def _deterministic_loader(model_name: str):
                loaded = _load_tiny_fixed_siglip2(model_name)
                loaded.model.load_state_dict(pretrained_snapshot, strict=True)
                return loaded

            args = _training_config(root)
            args.dataset = "prcc"
            args.validation_holdout_ids = 2
            args.validation_holdout_seed = 0
            args.image_height = 16
            args.image_width = 8
            args.reid_head = "bnneck"
            args.model_ema_decay = 0.5
            args.beta = 0.0
            args.retrieval_mode = "image_only"
            args.tfc_weight = 0.0
            args.gradient_accumulation_steps = 1

            job = build_training_job(args, siglip2_loader=_deterministic_loader)
            job.train_one_epoch(1, TrainBatchReporterRecorder())
            expected_ema_metrics = job.validate(1)

            ckpt_path = Path(tmp) / "last.pth"
            payload = _checkpoint_payload(
                job.model,
                job.optimizer,
                epoch=1,
                metrics=expected_ema_metrics,
                best_map=expected_ema_metrics.map,
                stage="stage2",
                checkpoint_metadata=job.checkpoint_metadata,
                auxiliary_state=job.auxiliary_state,
            )
            torch.save(payload, ckpt_path)

            # Verify alpha=0 reproduces EMA metrics and alpha=1 matches pure pretrained vision + checkpoint BNNeck.
            summary = probe_wise_ft(
                checkpoint_path=ckpt_path,
                data_root=root,
                alphas=(0.0, 0.5, 1.0),
                validation_holdout_ids=2,
                validation_holdout_seed=0,
                use_ema=True,
                precision_name="fp32",
                device_name="cpu",
                eval_batch_size=8,
                num_workers=0,
                rust_data_threads=1,
                siglip2_loader=_deterministic_loader,
            )

            self.assertEqual(summary["dataset"], "prcc")
            self.assertEqual(summary["validation_holdout_ids"], 2)
            self.assertEqual(summary["validation_holdout_seed"], 0)
            self.assertTrue(summary["use_ema"])
            self.assertEqual(summary["retrieval_mode"], "image_only")
            self.assertEqual(len(summary["results"]), 3)
            self.assertAlmostEqual(
                summary["results"][0]["mAP"], expected_ema_metrics.map, places=6
            )
            self.assertAlmostEqual(
                summary["results"][0]["same_clothes_mAP"],
                expected_ema_metrics.extras["same_clothes_mAP"],
                places=6,
            )

            # Check alpha=1.0 manually by replacing ONLY vision_model in EMA model with pretrained_snapshot.
            with job.auxiliary_state.model_ema.applied():
                vision_model = job.model.retrieval_model.image_encoder.siglip2_model.vision_model
                saved_vision = {k: v.detach().clone() for k, v in vision_model.state_dict().items()}
                pretrained_vision = {
                    k.removeprefix("vision_model."): v
                    for k, v in pretrained_snapshot.items()
                    if k.startswith("vision_model.")
                }
                vision_model.load_state_dict(pretrained_vision, strict=True)
                try:
                    # Validate using live path on swapped EMA weights (disable EMA swap inside validate).
                    from t2c_reid.jobs.siglip2_reid import (
                        _extract_features,
                        load_dataset_bundle,
                        JobDataConfig,
                    )
                    from t2c_reid.evaluation import evaluate_reid
                    from t2c_reid.transforms import Siglip2ImageTransform
                    from torch.utils.data import DataLoader
                    from t2c_reid.datasets import collate_reid_batches

                    data = load_dataset_bundle(
                        JobDataConfig("prcc", root, validation_holdout_ids=2, validation_holdout_seed=0),
                        Siglip2ImageTransform(
                            _deterministic_loader(args.siglip2_model_name).image_processor,
                            image_size=(16, 8),
                        ),
                        backend="python",
                    )
                    job.model.eval()
                    q_feats = _extract_features(
                        job.model,
                        DataLoader(data.query, batch_size=8, collate_fn=collate_reid_batches),
                        torch.device("cpu"),
                        "image_only",
                    )
                    g_feats = _extract_features(
                        job.model,
                        DataLoader(data.gallery, batch_size=8, collate_fn=collate_reid_batches),
                        torch.device("cpu"),
                        "image_only",
                    )
                    expected_a1 = evaluate_reid(
                        q_feats.features,
                        g_feats.features,
                        query_ids=q_feats.person_ids,
                        gallery_ids=g_feats.person_ids,
                        query_cams=q_feats.camera_ids,
                        gallery_cams=g_feats.camera_ids,
                        ranks=(1, 5, 10),
                        backend="rust",
                    )
                finally:
                    vision_model.load_state_dict(saved_vision, strict=True)
            self.assertAlmostEqual(
                summary["results"][2]["mAP"], expected_a1.map, places=6
            )

            # Live weights (--no-use-ema) path also works cleanly.
            live_summary = probe_wise_ft(
                checkpoint_path=ckpt_path,
                data_root=root,
                alphas=(0.0,),
                use_ema=False,
                precision_name="fp32",
                device_name="cpu",
                eval_batch_size=8,
                num_workers=0,
                rust_data_threads=1,
                siglip2_loader=_deterministic_loader,
            )
            self.assertFalse(live_summary["use_ema"])

            # Reject mismatched holdout seed to prevent evaluating on training identities.
            with self.assertRaisesRegex(ValueError, "validation_holdout_seed mismatch"):
                probe_wise_ft(
                    checkpoint_path=ckpt_path,
                    data_root=root,
                    alphas=(0.0,),
                    validation_holdout_ids=2,
                    validation_holdout_seed=1,
                    device_name="cpu",
                    num_workers=0,
                    siglip2_loader=_deterministic_loader,
                )

            # Verify CLI writes JSON summary cleanly.
            out_json = Path(tmp) / "wise_ft.json"
            with mock.patch(
                "scripts.experiments.probe_wise_ft.load_transformers_siglip2",
                side_effect=_deterministic_loader,
            ):
                exit_code = probe_wise_ft_main(
                    [
                        "--checkpoint",
                        str(ckpt_path),
                        "--data-root",
                        str(root),
                        "--alphas",
                        "0.0",
                        "0.2",
                        "--device",
                        "cpu",
                        "--precision",
                        "fp32",
                        "--num-workers",
                        "0",
                        "--output",
                        str(out_json),
                    ]
                )
            self.assertEqual(exit_code, 0)
            written = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(written["alphas"], [0.0, 0.2])
            self.assertAlmostEqual(written["results"][0]["mAP"], expected_ema_metrics.map, places=6)


if __name__ == "__main__":
    unittest.main()
