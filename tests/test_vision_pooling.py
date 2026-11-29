import unittest

import torch
from transformers import Siglip2Config, Siglip2Model, SiglipConfig, SiglipModel

from t2c_reid.features import l2_normalize
from t2c_reid.model import T2CReIDModel
from t2c_reid.prompts import PromptBank, PromptConfig
from t2c_reid.retrieval import FUSED_RETRIEVAL, IMAGE_ONLY_RETRIEVAL
from t2c_reid.siglip2_backbone import (
    DEFAULT_VISION_PART_SPLITS,
    TransformersSiglip2ImageEncoder,
    VISION_POOL_MAP,
    VISION_POOL_PART_MAP,
    _part_stripe_bounds,
    _run_attention_pooling_head,
)
from tests._siglip2_fakes import FakeSiglip2


def _tiny_fixed_siglip(
    *,
    image_size: int = 16,
    patch_size: int = 2,
    hidden_size: int = 8,
    num_hidden_layers: int = 6,
    num_attention_heads: int = 2,
) -> SiglipModel:
    config = SiglipConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": num_attention_heads,
            "max_position_embeddings": 12,
            "pad_token_id": 0,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "projection_size": hidden_size,
        },
        vision_config={
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "image_size": image_size,
            "patch_size": patch_size,
        },
    )
    return SiglipModel(config)


def _tiny_patchified_siglip2(
    *,
    patch_size: int = 2,
    num_patches: int = 64,
    hidden_size: int = 8,
    num_hidden_layers: int = 4,
    num_attention_heads: int = 2,
) -> Siglip2Model:
    config = Siglip2Config(
        text_config={
            "vocab_size": 32,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": num_attention_heads,
            "max_position_embeddings": 12,
            "pad_token_id": 0,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "projection_size": hidden_size,
        },
        vision_config={
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "patch_size": patch_size,
            "num_patches": num_patches,
        },
    )
    return Siglip2Model(config)


class _PromptMeanEncoder(torch.nn.Module):
    def forward(self, prompts: torch.Tensor) -> torch.Tensor:
        return prompts.mean(dim=1)


class _PlainImageEncoder(torch.nn.Module):
    def forward(
        self, images: torch.Tensor, camera_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        _ = camera_ids
        return images


class VisionPoolingDefaultsTest(unittest.TestCase):
    def test_default_map_mode_registers_zero_extra_state_dict_keys(self):
        torch.manual_seed(0)
        model = _tiny_fixed_siglip().eval()
        encoder = TransformersSiglip2ImageEncoder(model).eval()

        expected_keys = {f"siglip2_model.{key}" for key in model.state_dict()}
        self.assertEqual(set(encoder.state_dict()), expected_keys)
        self.assertEqual(encoder.vision_pool_mode, VISION_POOL_MAP)
        self.assertEqual(encoder.vision_part_splits, DEFAULT_VISION_PART_SPLITS)
        self.assertEqual(encoder.vision_multilayer_indices, ())
        self.assertEqual(encoder.num_parts, 0)
        self.assertEqual(encoder.extra_pooling_parameter_names(), frozenset())
        self.assertEqual(encoder.extra_pooling_parameters(), ())

    def test_default_map_mode_matches_official_forward_bitwise(self):
        torch.manual_seed(1)
        model = _tiny_fixed_siglip().eval()
        encoder = TransformersSiglip2ImageEncoder(model).eval()
        images = torch.randn(2, 3, 16, 8)

        with torch.no_grad():
            official = model.vision_model(
                pixel_values=images,
                interpolate_pos_encoding=True,
            ).pooler_output
            actual = encoder(images)
            visual_raw, part_feats = encoder.forward_with_parts(images)

        self.assertTrue(torch.equal(actual, official))
        self.assertTrue(torch.equal(visual_raw, official))
        self.assertEqual(part_feats, ())

    def test_default_map_mode_with_sie_has_no_extra_pooling_params(self):
        model = _tiny_fixed_siglip()
        encoder = TransformersSiglip2ImageEncoder(model, num_cameras=3, sie_coe=1.0)

        self.assertEqual(encoder.extra_pooling_parameter_names(), frozenset())
        self.assertEqual(encoder.extra_pooling_parameters(), ())
        expected_keys = {
            *(f"siglip2_model.{key}" for key in model.state_dict()),
            "sie_embedding.weight",
        }
        self.assertEqual(set(encoder.state_dict()), expected_keys)


class PartProbedMAPTest(unittest.TestCase):
    def test_shared_head_helper_matches_official_head_bitwise(self):
        torch.manual_seed(2)
        model = _tiny_fixed_siglip().eval()
        head = model.vision_model.head
        tokens = torch.randn(2, 12, 8)

        with torch.no_grad():
            official = head(tokens)
            shared = _run_attention_pooling_head(head, head.probe, tokens)

        self.assertTrue(torch.equal(shared, official))

    def test_stripe_bounds_match_canonical_reid_resolutions(self):
        self.assertEqual(_part_stripe_bounds(28, (0.25, 0.60)), ((0, 7), (7, 17), (17, 28)))
        self.assertEqual(_part_stripe_bounds(32, (0.25, 0.60)), ((0, 8), (8, 19), (19, 32)))
        self.assertEqual(_part_stripe_bounds(36, (0.25, 0.60)), ((0, 9), (9, 22), (22, 36)))
        self.assertEqual(_part_stripe_bounds(38, (0.25, 0.60)), ((0, 10), (10, 23), (23, 38)))
        self.assertEqual(_part_stripe_bounds(4, (0.25, 0.60)), ((0, 1), (1, 2), (2, 4)))

    def test_part_map_supports_custom_split_counts(self):
        torch.manual_seed(20)
        model = _tiny_fixed_siglip().eval()
        images = torch.randn(2, 3, 16, 8)
        for splits, expected_k in (((0.5,), 2), ((0.25, 0.5, 0.75), 4)):
            with self.subTest(splits=splits):
                encoder = TransformersSiglip2ImageEncoder(
                    model,
                    vision_pool_mode=VISION_POOL_PART_MAP,
                    vision_part_splits=splits,
                ).eval()
                self.assertEqual(encoder.num_parts, expected_k)
                self.assertEqual(tuple(encoder.part_probes.shape), (expected_k, 1, 8))
                self.assertEqual(tuple(encoder.part_gates.shape), (expected_k,))
                with torch.no_grad():
                    visual_raw, part_feats = encoder.forward_with_parts(images)
                self.assertEqual(tuple(visual_raw.shape), (2, 8))
                self.assertEqual(len(part_feats), expected_k)

    def test_state_dict_round_trip_preserves_part_map_and_multilayer_outputs(self):
        torch.manual_seed(21)
        source_model = _tiny_fixed_siglip(num_hidden_layers=5).eval()
        source = TransformersSiglip2ImageEncoder(
            source_model,
            num_cameras=2,
            sie_coe=1.0,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_part_splits=(0.25, 0.60),
            vision_multilayer_indices=(-2, -4),
        ).eval()
        with torch.no_grad():
            source.part_probes.add_(torch.randn_like(source.part_probes) * 0.2)
            source.part_gates.copy_(torch.tensor([0.3, -0.1, 0.5]))
            source.layer_gates.copy_(torch.tensor([0.4, -0.2]))

        target_model = _tiny_fixed_siglip(num_hidden_layers=5).eval()
        target = TransformersSiglip2ImageEncoder(
            target_model,
            num_cameras=2,
            sie_coe=1.0,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_part_splits=(0.25, 0.60),
            vision_multilayer_indices=(-2, -4),
        ).eval()
        target.load_state_dict(source.state_dict(), strict=True)

        images = torch.randn(2, 3, 16, 8)
        cameras = torch.tensor([0, 1])
        with torch.no_grad():
            src_raw, src_parts = source.forward_with_parts(images, cameras)
            dst_raw, dst_parts = target.forward_with_parts(images, cameras)

        self.assertTrue(torch.equal(src_raw, dst_raw))
        self.assertEqual(len(src_parts), len(dst_parts))
        for src_p, dst_p in zip(src_parts, dst_parts):
            self.assertTrue(torch.equal(src_p, dst_p))

    def test_part_map_init_matches_map_bitwise_with_and_without_sie(self):
        torch.manual_seed(3)
        model = _tiny_fixed_siglip().eval()
        images = torch.randn(2, 3, 16, 8)
        cameras = torch.tensor([0, 2])

        for sie_coe in (0.0, 1.0):
            with self.subTest(sie_coe=sie_coe):
                map_encoder = TransformersSiglip2ImageEncoder(
                    model, num_cameras=3, sie_coe=sie_coe
                ).eval()
                part_encoder = TransformersSiglip2ImageEncoder(
                    model,
                    num_cameras=3,
                    sie_coe=sie_coe,
                    vision_pool_mode=VISION_POOL_PART_MAP,
                    vision_part_splits=(0.25, 0.60),
                ).eval()
                if sie_coe > 0.0:
                    with torch.no_grad():
                        part_encoder.sie_embedding.weight.copy_(
                            map_encoder.sie_embedding.weight
                        )

                self.assertEqual(part_encoder.num_parts, 3)
                self.assertEqual(tuple(part_encoder.part_probes.shape), (3, 1, 8))
                self.assertEqual(tuple(part_encoder.part_gates.shape), (3,))
                self.assertTrue(torch.equal(part_encoder.part_gates, torch.zeros(3)))
                self.assertTrue(
                    torch.equal(
                        part_encoder.part_probes,
                        model.vision_model.head.probe.repeat(3, 1, 1),
                    )
                )
                self.assertNotEqual(
                    part_encoder.part_probes.data_ptr(),
                    model.vision_model.head.probe.data_ptr(),
                )

                with torch.no_grad():
                    expected = map_encoder(images, cameras)
                    visual_raw, part_feats = part_encoder.forward_with_parts(images, cameras)
                    forward_only = part_encoder(images, cameras)

                self.assertTrue(torch.equal(visual_raw, expected))
                self.assertTrue(torch.allclose(visual_raw, expected, atol=1e-6))
                self.assertTrue(torch.equal(forward_only, visual_raw))
                self.assertEqual(len(part_feats), 3)
                for feat in part_feats:
                    self.assertEqual(tuple(feat.shape), (2, 8))
                # Distinct spatial regions must produce distinct part features.
                self.assertFalse(torch.allclose(part_feats[0], part_feats[2]))
                self.assertFalse(torch.allclose(part_feats[0], expected))

    def test_part_map_does_not_mutate_head_probe_and_shares_head_weights(self):
        torch.manual_seed(4)
        model = _tiny_fixed_siglip()
        encoder = TransformersSiglip2ImageEncoder(
            model,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_part_splits=(0.25, 0.60),
        )
        head = model.vision_model.head
        original_probe = head.probe.detach().clone()
        original_ptr = head.probe.data_ptr()

        # Mutating part_probes must never affect head.probe.
        with torch.no_grad():
            encoder.part_probes.add_(0.25)
        self.assertTrue(torch.equal(head.probe, original_probe))

        images = torch.randn(2, 3, 16, 8)
        _, part_feats = encoder.forward_with_parts(images)
        loss = sum(feat.pow(2).sum() for feat in part_feats)
        loss.backward()

        self.assertEqual(head.probe.data_ptr(), original_ptr)
        self.assertTrue(torch.equal(head.probe, original_probe))
        self.assertIsNone(head.probe.grad)
        self.assertIsNotNone(encoder.part_probes.grad)
        self.assertGreater(float(encoder.part_probes.grad.abs().sum()), 0.0)
        self.assertIsNotNone(head.attention.in_proj_weight.grad)
        self.assertGreater(float(head.attention.in_proj_weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(head.layernorm.weight.grad)
        self.assertGreater(float(head.layernorm.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(head.mlp.fc1.weight.grad)
        self.assertGreater(float(head.mlp.fc1.weight.grad.abs().sum()), 0.0)

    def test_part_map_and_multilayer_support_patchified_siglip2(self):
        torch.manual_seed(5)
        model = _tiny_patchified_siglip2().eval()
        images = torch.randn(2, 3, 16, 8)
        cameras = torch.tensor([0, 1])

        for sie_coe in (0.0, 1.0):
            with self.subTest(sie_coe=sie_coe):
                base = TransformersSiglip2ImageEncoder(
                    model, num_cameras=2, sie_coe=sie_coe
                ).eval()
                enhanced = TransformersSiglip2ImageEncoder(
                    model,
                    num_cameras=2,
                    sie_coe=sie_coe,
                    vision_pool_mode=VISION_POOL_PART_MAP,
                    vision_part_splits=(0.25, 0.60),
                    vision_multilayer_indices=(-2, -4),
                ).eval()
                if sie_coe > 0.0:
                    with torch.no_grad():
                        enhanced.sie_embedding.weight.copy_(base.sie_embedding.weight)

                with torch.no_grad():
                    expected = base(images, cameras)
                    actual, parts = enhanced.forward_with_parts(images, cameras)

                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(len(parts), 3)


class MultiLayerFusionTest(unittest.TestCase):
    def test_multilayer_init_matches_map_bitwise_with_and_without_sie(self):
        torch.manual_seed(6)
        model = _tiny_fixed_siglip(num_hidden_layers=6).eval()
        images = torch.randn(2, 3, 16, 8)
        cameras = torch.tensor([0, 1])

        for sie_coe in (0.0, 1.0):
            with self.subTest(sie_coe=sie_coe):
                base = TransformersSiglip2ImageEncoder(
                    model, num_cameras=2, sie_coe=sie_coe
                ).eval()
                ml = TransformersSiglip2ImageEncoder(
                    model,
                    num_cameras=2,
                    sie_coe=sie_coe,
                    vision_multilayer_indices=(-2, -5),
                ).eval()
                if sie_coe > 0.0:
                    with torch.no_grad():
                        ml.sie_embedding.weight.copy_(base.sie_embedding.weight)

                self.assertEqual(ml.vision_multilayer_indices, (4, 1))
                self.assertTrue(torch.equal(ml.layer_gates, torch.zeros(2)))

                with torch.no_grad():
                    expected = base(images, cameras)
                    actual, parts = ml.forward_with_parts(images, cameras)

                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
                self.assertEqual(parts, ())

    def test_multilayer_exact_indexing_matches_output_hidden_states_no_sie_and_sie(self):
        torch.manual_seed(7)
        model = _tiny_fixed_siglip(num_hidden_layers=6).eval()
        images = torch.randn(2, 3, 16, 8)
        cameras = torch.tensor([0, 1])

        no_sie = TransformersSiglip2ImageEncoder(
            model, vision_multilayer_indices=(-2, -4)
        ).eval()
        zero_sie = TransformersSiglip2ImageEncoder(
            model, num_cameras=2, sie_coe=1.0, vision_multilayer_indices=(-2, -4)
        ).eval()
        pos_no_sie = TransformersSiglip2ImageEncoder(
            model, vision_multilayer_indices=(4, 2)
        ).eval()

        with torch.no_grad():
            zero_sie.sie_embedding.weight.zero_()
            gates = torch.tensor([0.6, -0.4])
            no_sie.layer_gates.copy_(gates)
            zero_sie.layer_gates.copy_(gates)
            pos_no_sie.layer_gates.copy_(gates)
            for idx in range(2):
                weight = torch.randn_like(no_sie.multilayer_norms[idx].weight)
                bias = torch.randn_like(no_sie.multilayer_norms[idx].bias)
                for enc in (no_sie, zero_sie, pos_no_sie):
                    enc.multilayer_norms[idx].weight.copy_(weight)
                    enc.multilayer_norms[idx].bias.copy_(bias)

            # Reference via official vision_model output_hidden_states=True:
            # hidden_states has length L+1 where hidden_states[i+1] is encoder.layers[i]
            # and hidden_states[-k] == hidden_states[(L - k) + 1].
            official = model.vision_model(
                pixel_values=images,
                interpolate_pos_encoding=True,
                output_hidden_states=True,
            )
            self.assertEqual(len(official.hidden_states), 7)
            fused_tokens = (
                official.last_hidden_state
                + torch.tanh(gates[0]) * no_sie.multilayer_norms[0](official.hidden_states[-2])
                + torch.tanh(gates[1]) * no_sie.multilayer_norms[1](official.hidden_states[-4])
            )
            reference = model.vision_model.head(fused_tokens)

            actual_no_sie = no_sie(images)
            actual_zero_sie = zero_sie(images, cameras)
            actual_pos = pos_no_sie(images)

        self.assertTrue(torch.allclose(actual_no_sie, reference, atol=1e-6))
        self.assertTrue(torch.equal(actual_no_sie, actual_zero_sie))
        self.assertTrue(torch.equal(actual_no_sie, actual_pos))
        self.assertFalse(torch.allclose(actual_no_sie, official.pooler_output))


class VisionPoolingGradientAndAutocastTest(unittest.TestCase):
    def test_zero_init_gates_receive_nonzero_gradients_at_step_zero(self):
        torch.manual_seed(8)
        model = _tiny_fixed_siglip(num_hidden_layers=5)
        encoder = TransformersSiglip2ImageEncoder(
            model,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_part_splits=(0.25, 0.60),
            vision_multilayer_indices=(-2, -4),
        )
        images = torch.randn(2, 3, 16, 8)

        visual_raw = encoder(images)
        visual_raw.pow(2).sum().backward()

        self.assertIsNotNone(encoder.part_gates.grad)
        self.assertIsNotNone(encoder.layer_gates.grad)
        self.assertTrue(torch.isfinite(encoder.part_gates.grad).all())
        self.assertTrue(torch.isfinite(encoder.layer_gates.grad).all())
        self.assertGreater(float(encoder.part_gates.grad.abs().min()), 0.0)
        self.assertGreater(float(encoder.layer_gates.grad.abs().min()), 0.0)

    def test_nonzero_gates_change_output_and_flow_grads_including_gradient_checkpointing(self):
        for use_gc in (False, True):
            for sie_coe in (0.0, 1.0):
                with self.subTest(gradient_checkpointing=use_gc, sie_coe=sie_coe):
                    torch.manual_seed(9)
                    model = _tiny_fixed_siglip(num_hidden_layers=5)
                    if use_gc:
                        model.gradient_checkpointing_enable()
                    encoder = TransformersSiglip2ImageEncoder(
                        model,
                        num_cameras=2,
                        sie_coe=sie_coe,
                        vision_pool_mode=VISION_POOL_PART_MAP,
                        vision_part_splits=(0.25, 0.60),
                        vision_multilayer_indices=(-2, -4),
                    )
                    images = torch.randn(2, 3, 16, 8)
                    cameras = torch.tensor([0, 1])

                    with torch.no_grad():
                        at_init = encoder(images, cameras)
                        encoder.part_gates.copy_(torch.tensor([0.3, -0.2, 0.4]))
                        encoder.layer_gates.copy_(torch.tensor([0.25, -0.35]))

                    visual_raw, part_feats = encoder.forward_with_parts(images, cameras)
                    self.assertFalse(torch.allclose(visual_raw, at_init))
                    self.assertEqual(len(part_feats), 3)

                    loss = visual_raw.pow(2).sum() + 0.1 * sum(
                        feat.pow(2).sum() for feat in part_feats
                    )
                    loss.backward()

                    for name in (
                        "part_probes",
                        "part_gates",
                        "layer_gates",
                        "multilayer_norms.0.weight",
                        "multilayer_norms.0.bias",
                        "multilayer_norms.1.weight",
                        "multilayer_norms.1.bias",
                    ):
                        param = dict(encoder.named_parameters())[name]
                        self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
                        self.assertTrue(torch.isfinite(param.grad).all(), msg=name)
                        self.assertGreater(float(param.grad.abs().sum()), 0.0, msg=name)

                    # Backbone gradients must also flow cleanly through GC layers.
                    for layer_idx in (0, 2, 4):
                        q_weight = model.vision_model.encoder.layers[layer_idx].self_attn.q_proj.weight
                        self.assertIsNotNone(q_weight.grad)
                        self.assertGreater(float(q_weight.grad.abs().sum()), 0.0)
                    self.assertIsNotNone(model.vision_model.head.probe.grad)
                    self.assertGreater(float(model.vision_model.head.probe.grad.abs().sum()), 0.0)
                    if sie_coe > 0.0:
                        self.assertIsNotNone(encoder.sie_embedding.weight.grad)
                        self.assertGreater(float(encoder.sie_embedding.weight.grad.abs().sum()), 0.0)

    def test_gradient_checkpointing_with_frozen_lower_layers_flows_to_upper_and_pooling(self):
        torch.manual_seed(10)
        model = _tiny_fixed_siglip(num_hidden_layers=5)
        model.gradient_checkpointing_enable()
        for param in model.vision_model.embeddings.parameters():
            param.requires_grad_(False)
        for param in model.vision_model.encoder.layers[0].parameters():
            param.requires_grad_(False)

        encoder = TransformersSiglip2ImageEncoder(
            model,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_multilayer_indices=(-2, -5),
        )
        with torch.no_grad():
            encoder.part_gates.fill_(0.2)
            encoder.layer_gates.fill_(0.2)

        visual_raw = encoder(torch.randn(2, 3, 16, 8))
        visual_raw.pow(2).sum().backward()

        self.assertIsNotNone(encoder.part_probes.grad)
        self.assertIsNotNone(encoder.layer_gates.grad)
        self.assertIsNotNone(encoder.multilayer_norms[1].weight.grad)
        self.assertIsNotNone(model.vision_model.encoder.layers[1].self_attn.q_proj.weight.grad)
        self.assertIsNone(model.vision_model.encoder.layers[0].self_attn.q_proj.weight.grad)

    def test_extra_pooling_parameter_names_partition_cleanly_for_optimizer(self):
        model = _tiny_fixed_siglip(num_hidden_layers=5)
        encoder = TransformersSiglip2ImageEncoder(
            model,
            num_cameras=3,
            sie_coe=1.0,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_multilayer_indices=(-2, -4),
        )

        expected_names = frozenset(
            {
                "part_probes",
                "part_gates",
                "layer_gates",
                "multilayer_norms.0.weight",
                "multilayer_norms.0.bias",
                "multilayer_norms.1.weight",
                "multilayer_norms.1.bias",
            }
        )
        actual_names = encoder.extra_pooling_parameter_names()
        self.assertEqual(actual_names, expected_names)

        named = dict(encoder.named_parameters())
        self.assertTrue(actual_names.issubset(named.keys()))
        self.assertTrue(all(not name.startswith("siglip2_model.") for name in actual_names))
        self.assertNotIn("sie_embedding.weight", actual_names)
        extra_params = encoder.extra_pooling_parameters()
        self.assertEqual(len(extra_params), len(expected_names))
        self.assertEqual(
            {id(param) for param in extra_params},
            {id(named[name]) for name in expected_names},
        )

    def test_cpu_bf16_autocast_runs_cleanly_with_part_map_and_multilayer(self):
        torch.manual_seed(11)
        model = _tiny_fixed_siglip(num_hidden_layers=5)
        base = TransformersSiglip2ImageEncoder(model)
        encoder = TransformersSiglip2ImageEncoder(
            model,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_multilayer_indices=(-2, -4),
        )
        with torch.no_grad():
            encoder.part_gates.fill_(0.2)
            encoder.layer_gates.fill_(0.2)
        images = torch.randn(2, 3, 16, 8)

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            base_out = base(images)
            visual_raw, part_feats = encoder.forward_with_parts(images)
            loss = visual_raw.float().pow(2).sum() + sum(
                feat.float().pow(2).sum() for feat in part_feats
            )
        loss.backward()

        self.assertEqual(visual_raw.dtype, base_out.dtype)
        self.assertTrue(torch.isfinite(visual_raw).all())
        for feat in part_feats:
            self.assertTrue(torch.isfinite(feat).all())
        self.assertTrue(torch.isfinite(encoder.part_probes.grad).all())
        self.assertTrue(torch.isfinite(encoder.part_gates.grad).all())
        self.assertTrue(torch.isfinite(encoder.layer_gates.grad).all())

    def test_gradient_checkpointing_works_for_part_map_only_and_multilayer_only(self):
        images = torch.randn(2, 3, 16, 8)
        for mode, ml_indices in (
            (VISION_POOL_PART_MAP, ()),
            (VISION_POOL_MAP, (-2, -4)),
        ):
            with self.subTest(mode=mode, ml_indices=ml_indices):
                torch.manual_seed(22)
                model = _tiny_fixed_siglip(num_hidden_layers=5)
                model.gradient_checkpointing_enable()
                encoder = TransformersSiglip2ImageEncoder(
                    model,
                    vision_pool_mode=mode,
                    vision_multilayer_indices=ml_indices,
                )
                with torch.no_grad():
                    if encoder.part_gates is not None:
                        encoder.part_gates.fill_(0.25)
                    if encoder.layer_gates is not None:
                        encoder.layer_gates.fill_(0.25)
                visual_raw, part_feats = encoder.forward_with_parts(images)
                loss = visual_raw.pow(2).sum() + sum(
                    feat.pow(2).sum() for feat in part_feats
                )
                loss.backward()
                for param in encoder.extra_pooling_parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(float(param.grad.abs().sum()), 0.0)

    def test_cuda_autocast_bf16_and_fp16_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA device not available")
        dtypes = [torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                torch.manual_seed(23)
                model = _tiny_fixed_siglip(num_hidden_layers=5).cuda()
                model.gradient_checkpointing_enable()
                base = TransformersSiglip2ImageEncoder(model, num_cameras=2, sie_coe=1.0).cuda()
                encoder = TransformersSiglip2ImageEncoder(
                    model,
                    num_cameras=2,
                    sie_coe=1.0,
                    vision_pool_mode=VISION_POOL_PART_MAP,
                    vision_multilayer_indices=(-2, -4),
                ).cuda()
                with torch.no_grad():
                    encoder.part_gates.fill_(0.2)
                    encoder.layer_gates.fill_(0.2)
                images = torch.randn(2, 3, 16, 8, device="cuda")
                cameras = torch.tensor([0, 1], device="cuda")

                with torch.autocast(device_type="cuda", dtype=dtype):
                    base_out = base(images, cameras)
                    visual_raw, part_feats = encoder.forward_with_parts(images, cameras)
                    loss = visual_raw.float().pow(2).sum() + sum(
                        feat.float().pow(2).sum() for feat in part_feats
                    )
                loss.backward()

                self.assertEqual(visual_raw.dtype, base_out.dtype)
                self.assertTrue(torch.isfinite(visual_raw).all())
                for feat in part_feats:
                    self.assertTrue(torch.isfinite(feat).all())
                for param in encoder.extra_pooling_parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(float(param.grad.abs().sum()), 0.0)


class VisionPoolingValidationTest(unittest.TestCase):
    def test_invalid_vision_pool_mode_rejected(self):
        model = _tiny_fixed_siglip()
        for bad_mode in ("gem", "cls", "", 123):
            with self.subTest(bad_mode=bad_mode):
                with self.assertRaisesRegex(ValueError, "vision_pool_mode"):
                    TransformersSiglip2ImageEncoder(model, vision_pool_mode=bad_mode)

    def test_invalid_vision_part_splits_rejected(self):
        model = _tiny_fixed_siglip()
        for bad_splits in (
            (),
            (0.0, 0.5),
            (0.5, 1.0),
            (-0.1, 0.5),
            (0.5, 1.2),
            (0.6, 0.25),
            (0.5, 0.5),
            (float("nan"),),
            (float("inf"),),
            (True,),
            "0.5",
        ):
            with self.subTest(bad_splits=bad_splits):
                with self.assertRaisesRegex(ValueError, "vision_part_splits"):
                    TransformersSiglip2ImageEncoder(
                        model,
                        vision_pool_mode=VISION_POOL_PART_MAP,
                        vision_part_splits=bad_splits,
                    )

    def test_empty_stripe_rows_rejected_at_forward(self):
        model = _tiny_fixed_siglip(image_size=16, patch_size=2)
        encoder = TransformersSiglip2ImageEncoder(
            model,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_part_splits=(0.25, 0.60),
        )
        # H=4, patch_size=2 -> H_p=2 -> round(0.25*2)=0 -> empty first stripe [0:0).
        with self.assertRaisesRegex(ValueError, "empty stripe"):
            encoder(torch.randn(1, 3, 4, 4))

        tight_encoder = TransformersSiglip2ImageEncoder(
            model,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_part_splits=(0.24, 0.26),
        )
        # H=8, patch_size=2 -> H_p=4 -> both round to 1 -> empty middle stripe [1:1).
        with self.assertRaisesRegex(ValueError, "empty stripe"):
            tight_encoder(torch.randn(1, 3, 8, 4))

        end_encoder = TransformersSiglip2ImageEncoder(
            model,
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_part_splits=(0.5, 0.95),
        )
        # H=8, patch_size=2 -> H_p=4 -> round(0.95*4)=4 -> empty last stripe [4:4).
        with self.assertRaisesRegex(ValueError, "empty stripe"):
            end_encoder(torch.randn(1, 3, 8, 4))

    def test_invalid_multilayer_indices_rejected(self):
        model = _tiny_fixed_siglip(num_hidden_layers=6)
        for bad_indices, pattern in (
            ((-1,), "final encoder"),
            ((5,), "final encoder"),
            ((-7,), "out of range"),
            ((6,), "out of range"),
            ((-2, -2), "duplicate"),
            ((-2, 4), "duplicate"),
            ((True,), "integers"),
            ((1.5,), "integers"),
            ("-2", "sequence of integers"),
        ):
            with self.subTest(bad_indices=bad_indices):
                with self.assertRaisesRegex(ValueError, pattern):
                    TransformersSiglip2ImageEncoder(
                        model, vision_multilayer_indices=bad_indices
                    )

        # FakeSiglip2 has CountingIdentityEncoder without encoder.layers.
        with self.assertRaisesRegex(ValueError, "encoder.layers"):
            TransformersSiglip2ImageEncoder(
                FakeSiglip2(), vision_multilayer_indices=(-2,)
            )

    def test_part_map_rejects_model_without_compatible_pooling_head(self):
        with self.assertRaisesRegex(ValueError, "probe"):
            TransformersSiglip2ImageEncoder(
                FakeSiglip2(), vision_pool_mode=VISION_POOL_PART_MAP
            )

        model = _tiny_fixed_siglip()
        model.vision_model.use_head = False
        with self.assertRaisesRegex(ValueError, "use_head"):
            TransformersSiglip2ImageEncoder(
                model, vision_pool_mode=VISION_POOL_PART_MAP
            )


class T2CReIDModelVisionPoolingIntegrationTest(unittest.TestCase):
    def _build_model(
        self,
        *,
        vision_pool_mode: str = VISION_POOL_MAP,
        vision_multilayer_indices: tuple[int, ...] = (),
        use_bnneck: bool = True,
        sie_coe: float = 0.0,
    ) -> tuple[T2CReIDModel, SiglipModel]:
        siglip = _tiny_fixed_siglip(num_hidden_layers=5)
        image_encoder = TransformersSiglip2ImageEncoder(
            siglip,
            num_cameras=3,
            sie_coe=sie_coe,
            vision_pool_mode=vision_pool_mode,
            vision_part_splits=(0.25, 0.60),
            vision_multilayer_indices=vision_multilayer_indices,
        )
        prompt_bank = PromptBank(
            PromptConfig(
                num_cameras=3,
                num_train_ids=4,
                context_length=2,
                embedding_dim=8,
            )
        )
        if use_bnneck:
            feature_head: torch.nn.Module = torch.nn.BatchNorm1d(8)
            feature_head.bias.requires_grad_(False)
        else:
            feature_head = torch.nn.Identity()
        model = T2CReIDModel(
            image_encoder=image_encoder,
            text_encoder=_PromptMeanEncoder(),
            prompt_bank=prompt_bank,
            beta=0.3,
            feature_head=feature_head,
        )
        return model, siglip

    def test_map_mode_stage2_omits_part_feats_and_keeps_existing_keys(self):
        torch.manual_seed(12)
        model, _ = self._build_model(vision_pool_mode=VISION_POOL_MAP)
        images = torch.randn(2, 3, 16, 8)
        cameras = torch.tensor([0, 1])
        persons = torch.tensor([0, 1])

        outputs = model.forward_stage2(images, cameras, persons)
        visual_raw, part_feats = model.encode_visual_with_parts(images, cameras)

        self.assertEqual(set(outputs), {"visual_raw", "bn", "visual", "retrieval"})
        self.assertNotIn("part_feats", outputs)
        self.assertEqual(part_feats, ())
        self.assertTrue(torch.equal(visual_raw, outputs["visual_raw"]))

    def test_part_map_stage2_exposes_part_feats_and_retrieval_uses_visual_raw_only(self):
        torch.manual_seed(13)
        model, siglip = self._build_model(
            vision_pool_mode=VISION_POOL_PART_MAP,
            vision_multilayer_indices=(-2, -4),
            use_bnneck=True,
            sie_coe=1.0,
        )
        with torch.no_grad():
            model.image_encoder.part_gates.copy_(torch.tensor([0.3, -0.1, 0.25]))
            model.image_encoder.layer_gates.copy_(torch.tensor([0.2, -0.15]))

        # Prime BNNeck stats, then verify eval retrieval parity.
        images = torch.randn(3, 3, 16, 8)
        cameras = torch.tensor([0, 1, 2])
        persons = torch.tensor([0, 1, 2])
        _ = model.forward_stage2(images, cameras, persons)

        model.eval()
        with torch.no_grad():
            outputs = model.forward_stage2(images, cameras, persons)
            retrieval_fused = model.encode_retrieval(
                images, cameras, retrieval_mode=FUSED_RETRIEVAL
            )
            retrieval_image = model.encode_retrieval(
                images, cameras, retrieval_mode=IMAGE_ONLY_RETRIEVAL
            )

        self.assertEqual(
            set(outputs),
            {"visual_raw", "bn", "visual", "retrieval", "part_feats"},
        )
        self.assertIsInstance(outputs["part_feats"], tuple)
        self.assertEqual(len(outputs["part_feats"]), 3)
        for feat in outputs["part_feats"]:
            self.assertEqual(tuple(feat.shape), (3, 8))
        self.assertTrue(torch.equal(retrieval_fused, outputs["retrieval"]))
        self.assertTrue(torch.equal(retrieval_image, l2_normalize(outputs["bn"])))

        # Backprop through part_feats flows to part_probes and backbone without touching feature_head.
        model.train()
        model.zero_grad(set_to_none=True)
        train_outputs = model.forward_stage2(images, cameras, persons)
        part_loss = sum(feat.pow(2).sum() for feat in train_outputs["part_feats"])
        part_loss.backward()

        self.assertIsNotNone(model.image_encoder.part_probes.grad)
        self.assertGreater(float(model.image_encoder.part_probes.grad.abs().sum()), 0.0)
        self.assertIsNone(model.feature_head.weight.grad)
        self.assertIsNone(siglip.vision_model.head.probe.grad)

    def test_plain_encoder_without_forward_with_parts_remains_compatible(self):
        prompt_bank = PromptBank(
            PromptConfig(num_cameras=2, num_train_ids=2, context_length=1, embedding_dim=4)
        )
        model = T2CReIDModel(
            image_encoder=_PlainImageEncoder(),
            text_encoder=_PromptMeanEncoder(),
            prompt_bank=prompt_bank,
            beta=0.5,
        )
        images = torch.randn(2, 4)
        cameras = torch.tensor([0, 1])

        outputs = model.forward_stage2(images, cameras, torch.tensor([0, 1]))
        raw, parts = model.encode_visual_with_parts(images, cameras)

        self.assertEqual(set(outputs), {"visual_raw", "bn", "visual", "retrieval"})
        self.assertEqual(parts, ())
        self.assertTrue(torch.equal(raw, images))


if __name__ == "__main__":
    unittest.main()
