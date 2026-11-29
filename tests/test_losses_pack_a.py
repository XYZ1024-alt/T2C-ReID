"""Offline unit tests for Wave 2 Pack A1 regularization and Pack A2 losses."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F
from transformers import SiglipConfig, SiglipModel, SiglipVisionConfig, SiglipVisionModel

from t2c_reid.losses import (
    BatchHardTripletLoss,
    CosineMarginClassifier,
    SupervisedContrastiveLoss,
    batch_hard_triplet,
    batch_hard_triplet_loss,
)
from t2c_reid.regularization import (
    L2SPRegularizer,
    _reference_dtype,
    apply_vision_attention_dropout,
    attach_vision_drop_path,
    drop_path,
)


def _tiny_siglip_vision_model(num_hidden_layers: int = 4) -> SiglipVisionModel:
    config = SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        image_size=8,
        patch_size=2,
        attention_dropout=0.0,
    )
    return SiglipVisionModel(config)


def _reference_supcon(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    camera_ids: torch.Tensor | None = None,
    cross_camera_boost: float = 1.0,
) -> torch.Tensor:
    normed = F.normalize(features.float(), p=2.0, dim=-1)
    sim = (normed @ normed.T) / temperature
    batch = features.shape[0]
    anchor_losses = []
    for i in range(batch):
        denom_terms = [sim[i, k] for k in range(batch) if k != i]
        if not denom_terms:
            continue
        lse = torch.logsumexp(torch.stack(denom_terms), dim=0)
        weighted_sum = torch.zeros((), dtype=torch.float32, device=features.device)
        total_weight = 0.0
        for j in range(batch):
            if j == i or int(labels[j]) != int(labels[i]):
                continue
            w = (
                cross_camera_boost
                if camera_ids is not None and int(camera_ids[j]) != int(camera_ids[i])
                else 1.0
            )
            weighted_sum = weighted_sum + w * (-(sim[i, j] - lse))
            total_weight += w
        if total_weight > 0.0:
            anchor_losses.append(weighted_sum / total_weight)
    if not anchor_losses:
        return normed.sum() * 0.0
    return torch.stack(anchor_losses).mean()


class CosineMarginClassifierTest(unittest.TestCase):
    def test_cosface_logits_with_and_without_targets(self):
        classifier = CosineMarginClassifier(
            in_features=3, num_classes=3, mode="cosface", scale=20.0, margin=0.25
        )
        with torch.no_grad():
            classifier.weight.copy_(torch.eye(3) * 2.5)
        features = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]])
        targets = torch.tensor([0, 2])

        no_target = classifier(features)
        expected_cos = torch.tensor([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
        torch.testing.assert_close(no_target, 20.0 * expected_cos)

        with_target = classifier(features, targets)
        expected_margin = expected_cos.clone()
        expected_margin[0, 0] -= 0.25
        expected_margin[1, 2] -= 0.25
        torch.testing.assert_close(with_target, 20.0 * expected_margin)

    def test_zero_margin_matches_untargeted_cosine_logits(self):
        for mode in ("cosface", "arcface"):
            with self.subTest(mode=mode):
                classifier = CosineMarginClassifier(
                    in_features=4, num_classes=3, mode=mode, scale=16.0, margin=0.0
                )
                features = torch.randn(5, 4)
                targets = torch.tensor([0, 1, 2, 0, 1])
                torch.testing.assert_close(
                    classifier(features, targets), classifier(features)
                )

    def test_arcface_normal_branch_fallback_branch_and_boundary_gradients(self):
        margin = 0.5
        scale = 30.0
        classifier = CosineMarginClassifier(
            in_features=2, num_classes=3, mode="arcface", scale=scale, margin=margin
        )
        with torch.no_grad():
            classifier.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0],   # class 0: +x
                        [0.0, 1.0],   # class 1: +y
                        [-1.0, 0.0],  # class 2: -x
                    ]
                )
            )
        # Row 0: cos=0.5 with class 0 (normal branch: cos > cos(pi - 0.5) ≈ -0.8776)
        # Row 1: cos=-0.95 with class 0 (fallback branch: cos <= cos(pi - 0.5))
        # Row 2: cos=+1.0 exact boundary with class 1
        # Row 3: cos=-1.0 exact boundary with class 2 (fallback branch)
        features = torch.tensor(
            [
                [0.5, math.sqrt(0.75)],
                [-0.95, math.sqrt(1.0 - 0.95**2)],
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            requires_grad=True,
        )
        targets = torch.tensor([0, 0, 1, 2])

        logits = classifier(features, targets)

        # Normal branch: exact cos(theta + margin)
        expected_normal = scale * math.cos(math.acos(0.5) + margin)
        self.assertAlmostEqual(float(logits[0, 0]), expected_normal, places=5)
        self.assertLess(float(logits[0, 0]), scale * 0.5)

        # Non-target entries are untouched scaled cosines.
        self.assertAlmostEqual(float(logits[0, 1]), scale * math.sqrt(0.75), places=5)

        # Fallback branch: cos - sin(pi - margin) * margin
        mm = math.sin(math.pi - margin) * margin
        self.assertAlmostEqual(float(logits[1, 0]), scale * (-0.95 - mm), places=5)
        self.assertAlmostEqual(float(logits[3, 2]), scale * (-1.0 - mm), places=5)

        loss = F.cross_entropy(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertTrue(torch.isfinite(classifier.weight.grad).all())
        # On the fallback row (row 1, target class 0 = [+1, 0]), gradient descent
        # must pull x-component positively (so dL/dx < 0) rather than wrapping around.
        self.assertLess(float(features.grad[1, 0]), 0.0)
        # On the normal row (row 0, target class 0 = [+1, 0]), dL/dx < 0 too.
        self.assertLess(float(features.grad[0, 0]), 0.0)

    def test_fp32_precision_under_actual_autocast(self):
        # Craft tiny perturbations (1e-4) that BF16 rounding would collapse if
        # matmul/normalization did not run in FP32 with autocast disabled.
        for mode in ("cosface", "arcface"):
            with self.subTest(mode=mode):
                torch.manual_seed(11)
                classifier = CosineMarginClassifier(
                    in_features=8, num_classes=4, mode=mode, scale=30.0, margin=0.3
                )
                base = torch.randn(4, 8)
                delta = torch.full_like(base, 1e-4)
                features_a = base.clone().requires_grad_(True)
                features_b = (base + delta).requires_grad_(True)
                targets = torch.tensor([0, 1, 2, 3])

                expected_a = classifier(features_a, targets)
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    autocast_a = classifier(features_a, targets)
                    autocast_b = classifier(features_b, targets)

                self.assertEqual(autocast_a.dtype, torch.float32)
                torch.testing.assert_close(autocast_a, expected_a, rtol=0.0, atol=0.0)
                self.assertFalse(torch.equal(autocast_a, autocast_b))

                loss = F.cross_entropy(autocast_a, targets)
                loss.backward()
                self.assertTrue(torch.isfinite(features_a.grad).all())
                self.assertTrue(torch.isfinite(classifier.weight.grad).all())

    def test_validation_rejects_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            CosineMarginClassifier(4, 3, mode="sphereface")
        with self.assertRaisesRegex(ValueError, "scale"):
            CosineMarginClassifier(4, 3, scale=0.0)
        with self.assertRaisesRegex(ValueError, "margin"):
            CosineMarginClassifier(4, 3, mode="cosface", margin=-0.1)
        with self.assertRaisesRegex(ValueError, "arcface margin"):
            CosineMarginClassifier(4, 3, mode="arcface", margin=math.pi)
        with self.assertRaisesRegex(ValueError, "in_features"):
            CosineMarginClassifier(0, 3)
        with self.assertRaisesRegex(ValueError, "num_classes"):
            CosineMarginClassifier(4, 0)

        classifier = CosineMarginClassifier(4, 3)
        with self.assertRaisesRegex(ValueError, "rank-2"):
            classifier(torch.randn(4))
        with self.assertRaisesRegex(ValueError, "in_features"):
            classifier(torch.randn(2, 5))
        with self.assertRaisesRegex(ValueError, "outside"):
            classifier(torch.randn(2, 4), torch.tensor([0, 3]))
        with self.assertRaisesRegex(ValueError, "torch.long"):
            classifier(torch.randn(2, 4), torch.tensor([0.0, 1.0]))


class BatchHardTripletPackATest(unittest.TestCase):
    def test_default_behavior_is_bitwise_identical_for_function_and_module(self):
        torch.manual_seed(3)
        features = torch.randn(8, 6)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

        for metric in ("euclidean", "cosine"):
            with self.subTest(metric=metric):
                fn_res = batch_hard_triplet(features, labels, margin=0.3, metric=metric)
                fn_loss = batch_hard_triplet_loss(features, labels, margin=0.3, metric=metric)
                mod = BatchHardTripletLoss(margin=0.3, metric=metric)
                mod_res = mod.forward_with_stats(features, labels)
                mod_loss = mod(features, labels)

                self.assertTrue(torch.equal(fn_res.loss, fn_loss))
                self.assertTrue(torch.equal(mod_res.loss, fn_res.loss))
                self.assertTrue(torch.equal(mod_loss, fn_res.loss))
                self.assertTrue(torch.equal(mod_res.active_fraction, fn_res.active_fraction))

    def test_soft_margin_keeps_gradients_alive_when_hinge_is_inert_and_reports_diagnostic_activity(self):
        # Well-separated clusters: d_p = 0.1, d_n = 9.9 -> d_p - d_n + 0.3 = -9.5 < 0.
        features_hard = torch.tensor([[0.0], [0.1], [10.0], [10.1]], requires_grad=True)
        features_soft = features_hard.detach().clone().requires_grad_(True)
        labels = torch.tensor([0, 0, 1, 1])

        hard = BatchHardTripletLoss(margin=0.3, metric="euclidean", soft_margin=False)
        soft = BatchHardTripletLoss(
            margin=0.3, metric="euclidean", soft_margin=True, soft_scale=1.0
        )

        hard_res = hard.forward_with_stats(features_hard, labels)
        soft_res = soft.forward_with_stats(features_soft, labels)

        self.assertEqual(float(hard_res.loss), 0.0)
        self.assertEqual(float(hard_res.active_fraction), 0.0)
        self.assertEqual(float(soft_res.active_fraction), 0.0)
        expected_soft = F.softplus(torch.tensor(0.1 - 9.9))
        torch.testing.assert_close(soft_res.loss, expected_soft, atol=1e-5, rtol=1e-4)
        self.assertGreater(float(soft_res.loss), 0.0)

        hard_res.loss.backward()
        soft_res.loss.backward()
        self.assertEqual(float(features_hard.grad.abs().sum()), 0.0)
        self.assertGreater(float(features_soft.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(features_soft.grad).all())

    def test_soft_margin_handles_invalid_singleton_rows_with_large_soft_scale(self):
        # Anchor index 4 has no positive (singleton ID 2); large soft_scale must
        # not overflow sentinel distances into -inf/NaN gradients.
        features = torch.tensor(
            [[0.0, 0.0], [0.2, 0.0], [1.0, 0.0], [1.2, 0.0], [5.0, 0.0]],
            requires_grad=True,
        )
        labels = torch.tensor([0, 0, 1, 1, 2])
        loss_fn = BatchHardTripletLoss(
            margin=0.3, metric="euclidean", soft_margin=True, soft_scale=50.0
        )

        result = loss_fn.forward_with_stats(features, labels)
        result.loss.backward()

        self.assertTrue(torch.isfinite(result.loss))
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_cross_camera_positives_selects_different_camera_and_falls_back_when_absent(self):
        # Identity 0 (indices 0, 1, 2):
        #   0 (cam 0) at x=0.0
        #   1 (cam 0) at x=0.9  -> same-camera positive is FARTHER (d=0.9)
        #   2 (cam 1) at x=0.3  -> cross-camera positive is CLOSER (d=0.3)
        # Identity 1 (indices 3, 4): both in cam 0 (no cross-camera positive -> fallback!)
        #   3 (cam 0) at x=5.0
        #   4 (cam 0) at x=5.4  -> same-camera positive (d=0.4)
        features = torch.tensor([[0.0], [0.9], [0.3], [5.0], [5.4]])
        labels = torch.tensor([0, 0, 0, 1, 1])
        cameras = torch.tensor([0, 0, 1, 0, 0])

        loss_fn = BatchHardTripletLoss(
            margin=5.0, metric="euclidean", cross_camera_positives=True
        )
        standard_fn = BatchHardTripletLoss(
            margin=5.0, metric="euclidean", cross_camera_positives=False
        )

        cross_loss = loss_fn(features, labels, camera_ids=cameras)
        std_loss = standard_fn(features, labels)
        fallback_none_cam = loss_fn(features, labels, camera_ids=None)

        # Per-anchor hardest positive under cross_camera_positives=True:
        #   anchor 0 (cam 0): only cross-cam pos is 2 (cam 1) -> d_p=0.3, d_n=5.0 -> relu(0.3)=0.3
        #   anchor 1 (cam 0): only cross-cam pos is 2 (cam 1) -> d_p=0.6, d_n=4.1 -> relu(1.5)=1.5
        #   anchor 2 (cam 1): cross-cam positives are 0,1 (cam 0) -> max(0.3,0.6)=0.6, d_n=4.7 -> relu(0.9)=0.9
        #   anchor 3 (cam 0): no cross-cam pos -> fallback to 4 -> d_p=0.4, d_n=4.1 -> relu(1.3)=1.3
        #   anchor 4 (cam 0): no cross-cam pos -> fallback to 3 -> d_p=0.4, d_n=4.5 -> relu(0.9)=0.9
        expected_cross = (0.3 + 1.5 + 0.9 + 1.3 + 0.9) / 5.0
        self.assertAlmostEqual(float(cross_loss), expected_cross, places=5)
        self.assertNotAlmostEqual(float(cross_loss), float(std_loss), places=3)
        self.assertTrue(torch.equal(fallback_none_cam, std_loss))

    def test_fp32_precision_under_actual_autocast(self):
        # BF16 ULP at 1.0 is 7.8e-3, so 2e-3 shifts vanish under BF16 matmul
        # rounding while (2e-3)^2 = 4e-6 stays well-resolved in FP32.
        base = torch.tensor([[1.0, 0.0], [1.0, 2e-3], [1.0, 4e-3], [1.0, 6e-3]])
        labels = torch.tensor([0, 0, 1, 1])
        cameras = torch.tensor([0, 1, 0, 1])
        features = base.clone().requires_grad_(True)
        loss_fn = BatchHardTripletLoss(
            margin=0.3,
            metric="euclidean",
            soft_margin=True,
            soft_scale=10.0,
            cross_camera_positives=True,
        )

        expected = loss_fn.forward_with_stats(features, labels, camera_ids=cameras)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = loss_fn.forward_with_stats(features, labels, camera_ids=cameras)

        self.assertEqual(actual.loss.dtype, torch.float32)
        torch.testing.assert_close(actual.loss, expected.loss, rtol=0.0, atol=0.0)
        actual.loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertGreater(float(features.grad.abs().sum()), 0.0)

    def test_validation_rejects_invalid_configs_and_cameras(self):
        with self.assertRaisesRegex(ValueError, "unsupported triplet metric"):
            BatchHardTripletLoss(metric="manhattan")
        with self.assertRaisesRegex(ValueError, "soft_scale"):
            BatchHardTripletLoss(soft_margin=True, soft_scale=0.0)
        loss_fn = BatchHardTripletLoss(cross_camera_positives=True)
        with self.assertRaisesRegex(ValueError, "camera_ids"):
            loss_fn(
                torch.randn(4, 3),
                torch.tensor([0, 0, 1, 1]),
                camera_ids=torch.tensor([0, 1, 0]),
            )
        with self.assertRaisesRegex(ValueError, "camera_ids"):
            loss_fn(
                torch.randn(4, 3),
                torch.tensor([0, 0, 1, 1]),
                camera_ids=torch.tensor([0.0, 1.0, 0.0, 1.0]),
            )


class SupervisedContrastiveLossTest(unittest.TestCase):
    def test_matches_reference_formula_without_and_with_cross_camera_boost(self):
        torch.manual_seed(17)
        features = torch.randn(6, 5)
        labels = torch.tensor([0, 0, 0, 1, 1, 1])
        cameras = torch.tensor([0, 0, 1, 0, 1, 2])

        for boost, cams in ((1.0, None), (1.0, cameras), (2.5, cameras)):
            with self.subTest(boost=boost, has_cams=cams is not None):
                criterion = SupervisedContrastiveLoss(
                    temperature=0.07, cross_camera_boost=boost
                )
                actual = criterion(features, labels, camera_ids=cams)
                expected = _reference_supcon(
                    features,
                    labels,
                    temperature=0.07,
                    camera_ids=cams,
                    cross_camera_boost=boost,
                )
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_cross_camera_boost_increases_pull_on_hard_cross_camera_positive(self):
        # Anchor 0 (id=0, cam=0) is close to same-cam positive 1 (id=0, cam=0),
        # far from cross-cam positive 2 (id=0, cam=1), and far from negative 3 (id=1, cam=0).
        base = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.98, 0.2, 0.0],
                [0.2, 0.98, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        labels = torch.tensor([0, 0, 0, 1])
        cameras = torch.tensor([0, 0, 1, 0])

        grads = {}
        losses = {}
        for boost in (1.0, 3.0):
            feats = base.clone().requires_grad_(True)
            loss = SupervisedContrastiveLoss(
                temperature=0.2, cross_camera_boost=boost
            )(feats, labels, camera_ids=cameras)
            loss.backward()
            losses[boost] = float(loss.detach())
            grads[boost] = feats.grad.detach().clone()

        # Cross-camera positive (row 2) is harder, so boosting it raises loss
        # and strengthens the pull gradient along +y on anchor 0 (dL/dy more negative).
        self.assertGreater(losses[3.0], losses[1.0])
        self.assertLess(float(grads[3.0][0, 1]), float(grads[1.0][0, 1]))

    def test_cross_camera_boost_below_one_normalizes_by_actual_weight_sum(self):
        # Single cross-camera positive per anchor (weight_sum = 0.5 < 1.0):
        # exact weighted average must equal unweighted SupCon (boost=1.0).
        torch.manual_seed(29)
        features = torch.randn(4, 6, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        cameras = torch.tensor([0, 1, 0, 1])

        unweighted = SupervisedContrastiveLoss(
            temperature=0.07, cross_camera_boost=1.0
        )(features, labels, camera_ids=cameras)
        half_boost = SupervisedContrastiveLoss(
            temperature=0.07, cross_camera_boost=0.5
        )(features, labels, camera_ids=cameras)

        torch.testing.assert_close(half_boost, unweighted, atol=1e-6, rtol=1e-6)
        half_boost.backward()
        self.assertTrue(torch.isfinite(features.grad).all())

        # Mixed same-camera + cross-camera positives with boost < 1.0 matches reference.
        mixed_feats = torch.randn(6, 5)
        mixed_labels = torch.tensor([0, 0, 0, 1, 1, 1])
        mixed_cams = torch.tensor([0, 0, 1, 0, 1, 1])
        actual_mixed = SupervisedContrastiveLoss(
            temperature=0.07, cross_camera_boost=0.5
        )(mixed_feats, mixed_labels, camera_ids=mixed_cams)
        expected_mixed = _reference_supcon(
            mixed_feats,
            mixed_labels,
            temperature=0.07,
            camera_ids=mixed_cams,
            cross_camera_boost=0.5,
        )
        torch.testing.assert_close(actual_mixed, expected_mixed, atol=1e-5, rtol=1e-5)

    def test_handles_anchors_with_zero_positives_and_all_unique_batches_gracefully(self):
        # Mixed batch: IDs 0 (pair), 1 (singleton), 2 (singleton).
        features = torch.tensor(
            [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [-1.0, 0.0]], requires_grad=True
        )
        labels = torch.tensor([0, 0, 1, 2])
        criterion = SupervisedContrastiveLoss(temperature=0.1)

        loss = criterion(features, labels)
        expected = _reference_supcon(features, labels, temperature=0.1)
        torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())

        # All unique IDs -> zero positives for every anchor -> differentiable FP32 zero.
        unique_feats = torch.randn(4, 3, requires_grad=True)
        unique_loss = criterion(unique_feats, torch.tensor([0, 1, 2, 3]))
        self.assertEqual(unique_loss.dtype, torch.float32)
        self.assertEqual(float(unique_loss), 0.0)
        unique_loss.backward()
        self.assertTrue(torch.equal(unique_feats.grad, torch.zeros_like(unique_feats)))

        # Single-sample batch -> differentiable FP32 zero.
        single_feat = torch.randn(1, 3, requires_grad=True)
        single_loss = criterion(single_feat, torch.tensor([0]))
        self.assertEqual(single_loss.dtype, torch.float32)
        self.assertEqual(float(single_loss), 0.0)
        single_loss.backward()
        self.assertTrue(torch.equal(single_feat.grad, torch.zeros_like(single_feat)))

    def test_fp32_precision_under_actual_autocast(self):
        torch.manual_seed(23)
        features = torch.randn(6, 8, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        cameras = torch.tensor([0, 1, 0, 1, 0, 1])
        criterion = SupervisedContrastiveLoss(temperature=0.07, cross_camera_boost=2.0)

        expected = criterion(features, labels, camera_ids=cameras)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = criterion(features, labels, camera_ids=cameras)

        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        actual.backward()
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_validation_rejects_invalid_args(self):
        with self.assertRaisesRegex(ValueError, "temperature"):
            SupervisedContrastiveLoss(temperature=0.0)
        with self.assertRaisesRegex(ValueError, "cross_camera_boost"):
            SupervisedContrastiveLoss(cross_camera_boost=-1.0)
        criterion = SupervisedContrastiveLoss()
        with self.assertRaisesRegex(ValueError, "camera_ids"):
            criterion(
                torch.randn(4, 3),
                torch.tensor([0, 0, 1, 1]),
                camera_ids=torch.tensor([0, 1]),
            )


class L2SPRegularizerTest(unittest.TestCase):
    def test_decoupled_pull_direction_lr_scaling_and_untracked_exclusion(self):
        p0_fast = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
        p0_slow = torch.tensor([[2.0, 0.0], [-1.0, 1.0]])
        p_fast = torch.nn.Parameter(p0_fast.clone())
        p_slow = torch.nn.Parameter(p0_slow.clone())
        p_untracked = torch.nn.Parameter(torch.tensor([[5.0, 5.0]]))

        regularizer = L2SPRegularizer([p_fast, p_slow], weight=0.5)
        self.assertEqual(regularizer.num_parameters, 2)

        # Drift parameters away from their pretrained snapshot p0.
        with torch.no_grad():
            p_fast.add_(torch.tensor([[2.0, -2.0], [1.0, -1.0]]))
            p_slow.add_(torch.tensor([[-4.0, 2.0], [2.0, 0.0]]))
            p_untracked_before = p_untracked.clone()

        fast_before = p_fast.detach().clone()
        slow_before = p_slow.detach().clone()
        optimizer = torch.optim.AdamW(
            [
                {"params": [p_fast], "lr": 0.2},
                {"params": [p_slow], "lr": 0.02},
                {"params": [p_untracked], "lr": 0.5},
            ]
        )

        updated = regularizer.step(optimizer)

        self.assertEqual(updated, 2)
        expected_fast = fast_before + (0.2 * 0.5) * (p0_fast - fast_before)
        expected_slow = slow_before + (0.02 * 0.5) * (p0_slow - slow_before)
        torch.testing.assert_close(p_fast.detach(), expected_fast)
        torch.testing.assert_close(p_slow.detach(), expected_slow)
        self.assertTrue(torch.equal(p_untracked.detach(), p_untracked_before))
        # Confirm strictly closer to p0 after the pull.
        self.assertLess(
            float((p_fast.detach() - p0_fast).norm()),
            float((fast_before - p0_fast).norm()),
        )

    def test_zero_weight_is_noop(self):
        p = torch.nn.Parameter(torch.tensor([[1.0, 2.0]]))
        regularizer = L2SPRegularizer([p], weight=0.0)
        with torch.no_grad():
            p.add_(10.0)
        before = p.detach().clone()
        optimizer = torch.optim.SGD([p], lr=0.1)

        self.assertEqual(regularizer.step(optimizer), 0)
        self.assertTrue(torch.equal(p.detach(), before))

    def test_compact_storage_dtype_to_device_and_from_module(self):
        layer = torch.nn.Linear(4, 3, bias=True)
        regularizer = L2SPRegularizer.from_module(
            layer, weight=0.1, matrix_only=True, storage_dtype=torch.bfloat16
        )
        self.assertEqual(regularizer.num_parameters, 1)
        ref = regularizer.reference_for(layer.weight)
        self.assertIsNotNone(ref)
        self.assertEqual(ref.dtype, torch.bfloat16)
        self.assertIsNone(regularizer.reference_for(layer.bias))

        # Verify CUDA auto-compact policy selects BF16 for FP32/BF16 weights.
        self.assertEqual(
            _reference_dtype(layer.weight, torch.device("cuda"), None),
            torch.bfloat16,
        )
        self.assertEqual(
            _reference_dtype(layer.weight, torch.device("cpu"), None),
            torch.float32,
        )

        # .to(device) returns self and steps cleanly on CPU.
        moved = regularizer.to(torch.device("cpu"))
        self.assertIs(moved, regularizer)
        with torch.no_grad():
            layer.weight.add_(1.0)
        before = layer.weight.detach().clone()
        optimizer = torch.optim.SGD([layer.weight], lr=0.5)
        regularizer.step(optimizer)
        self.assertFalse(torch.equal(layer.weight.detach(), before))
        self.assertEqual(layer.weight.dtype, torch.float32)

    def test_validation_rejects_invalid_inputs(self):
        p = torch.nn.Parameter(torch.ones(2, 2))
        with self.assertRaisesRegex(ValueError, "weight"):
            L2SPRegularizer([p], weight=-0.1)
        with self.assertRaisesRegex(ValueError, "finite"):
            L2SPRegularizer([p], weight=float("nan"))
        with self.assertRaisesRegex(TypeError, "weight"):
            L2SPRegularizer([p], weight=True)
        with self.assertRaisesRegex(TypeError, "tensor"):
            L2SPRegularizer(["not_a_tensor"], weight=0.1)
        with self.assertRaisesRegex(ValueError, "floating-point"):
            L2SPRegularizer([torch.ones(2, dtype=torch.long)], weight=0.1)


class VisionRegularizationTest(unittest.TestCase):
    def test_apply_vision_attention_dropout_propagates_to_config_and_all_layers(self):
        vision_model = _tiny_siglip_vision_model(num_hidden_layers=4)
        self.assertEqual(vision_model.config.attention_dropout, 0.0)
        for layer in vision_model.encoder.layers:
            self.assertEqual(layer.self_attn.dropout, 0.0)

        updated = apply_vision_attention_dropout(vision_model, 0.15)

        self.assertEqual(updated, 4)
        self.assertEqual(vision_model.config.attention_dropout, 0.15)
        for layer in vision_model.encoder.layers:
            self.assertEqual(layer.self_attn.dropout, 0.15)

        # Resetting back to 0.0 also updates every layer.
        self.assertEqual(apply_vision_attention_dropout(vision_model, 0.0), 4)
        self.assertEqual(vision_model.config.attention_dropout, 0.0)
        for layer in vision_model.encoder.layers:
            self.assertEqual(layer.self_attn.dropout, 0.0)

    def test_apply_vision_attention_dropout_validation(self):
        vision_model = _tiny_siglip_vision_model(num_hidden_layers=2)
        for bad in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
            with self.subTest(dropout=bad), self.assertRaisesRegex(ValueError, "dropout"):
                apply_vision_attention_dropout(vision_model, bad)
        with self.assertRaisesRegex(TypeError, "dropout"):
            apply_vision_attention_dropout(vision_model, True)

    def test_drop_path_is_per_sample_and_inverted_scaled(self):
        torch.manual_seed(0)
        x = torch.ones(64, 5, 4)
        out = drop_path(x, drop_prob=0.5, training=True)

        # Every sample is either all 0.0 or all 1/(1-0.5)=2.0 across tokens & dims.
        per_sample_min = out.amin(dim=(1, 2))
        per_sample_max = out.amax(dim=(1, 2))
        self.assertTrue(torch.equal(per_sample_min, per_sample_max))
        unique_vals = set(per_sample_min.tolist())
        self.assertEqual(unique_vals, {0.0, 2.0})

        # Eval mode is identity.
        self.assertTrue(torch.equal(drop_path(x, drop_prob=0.5, training=False), x))

    def test_attach_vision_drop_path_zero_state_dict_diff_and_train_eval_behavior(self):
        torch.manual_seed(5)
        vision_model = _tiny_siglip_vision_model(num_hidden_layers=4)
        reference_model = _tiny_siglip_vision_model(num_hidden_layers=4)
        reference_model.load_state_dict(vision_model.state_dict())

        # Rate 0.0 returns no handles.
        self.assertEqual(attach_vision_drop_path(vision_model, 0.0), [])

        state_before = {k: v.clone() for k, v in vision_model.state_dict().items()}
        handles = attach_vision_drop_path(vision_model, 0.5)
        # Linear schedule on 4 layers: p_0=0 (skipped), p_1, p_2, p_3 > 0 -> 3 * 2 = 6 hooks.
        self.assertEqual(len(handles), 6)

        # Zero state_dict diff.
        state_after = vision_model.state_dict()
        self.assertEqual(list(state_after.keys()), list(state_before.keys()))
        for key in state_before:
            self.assertTrue(torch.equal(state_after[key], state_before[key]))

        images = torch.randn(4, 3, 8, 8)

        # Eval mode: completely disabled and bitwise identical to unhooked model.
        vision_model.eval()
        reference_model.eval()
        with torch.no_grad():
            eval_out = vision_model(pixel_values=images).pooler_output
            ref_out = reference_model(pixel_values=images).pooler_output
        self.assertTrue(torch.equal(eval_out, ref_out))

        # Train mode: stochastic across seeds, deterministic for identical seed.
        vision_model.train()
        torch.manual_seed(101)
        train_a1 = vision_model(pixel_values=images).pooler_output
        torch.manual_seed(101)
        train_a2 = vision_model(pixel_values=images).pooler_output
        torch.manual_seed(202)
        train_b = vision_model(pixel_values=images).pooler_output
        self.assertTrue(torch.equal(train_a1, train_a2))
        self.assertFalse(torch.allclose(train_a1, train_b))

        # Removing handles restores exact unhooked forward in train mode.
        for handle in handles:
            handle.remove()
        reference_model.train()
        with torch.no_grad():
            restored = vision_model(pixel_values=images).pooler_output
            ref_train = reference_model(pixel_values=images).pooler_output
        self.assertTrue(torch.equal(restored, ref_train))

    def test_attach_vision_drop_path_matches_under_gradient_checkpointing(self):
        torch.manual_seed(19)
        plain_model = _tiny_siglip_vision_model(num_hidden_layers=4)
        gc_model = _tiny_siglip_vision_model(num_hidden_layers=4)
        gc_model.load_state_dict(plain_model.state_dict())

        # Enable HF GradientCheckpointingLayer (default use_reentrant=False, preserve_rng_state=True).
        gc_model.gradient_checkpointing_enable()
        self.assertTrue(gc_model.is_gradient_checkpointing)

        plain_keys_before = list(plain_model.state_dict().keys())
        plain_handles = attach_vision_drop_path(plain_model, 0.5)
        gc_handles = attach_vision_drop_path(gc_model, 0.5)
        self.assertEqual(len(plain_handles), 6)
        self.assertEqual(len(gc_handles), 6)
        self.assertEqual(list(gc_model.state_dict().keys()), plain_keys_before)

        plain_model.train()
        gc_model.train()
        images = torch.randn(4, 3, 8, 8)

        torch.manual_seed(777)
        plain_out = plain_model(pixel_values=images).pooler_output
        plain_out.pow(2).mean().backward()

        torch.manual_seed(777)
        gc_out = gc_model(pixel_values=images).pooler_output
        gc_out.pow(2).mean().backward()

        torch.testing.assert_close(gc_out, plain_out, atol=1e-6, rtol=1e-6)
        for (name, p_plain), (_, p_gc) in zip(
            plain_model.named_parameters(), gc_model.named_parameters(), strict=True
        ):
            self.assertIsNotNone(p_gc.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(p_gc.grad).all(), msg=f"non-finite grad for {name}")
            torch.testing.assert_close(p_gc.grad, p_plain.grad, atol=1e-5, rtol=1e-5)

        for handle in (*plain_handles, *gc_handles):
            handle.remove()

    def test_works_on_siglip_model_vision_tower(self):
        config = SiglipConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 12,
                "pad_token_id": 0,
                "bos_token_id": 2,
                "eos_token_id": 1,
                "projection_size": 16,
            },
            vision_config={
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 3,
                "num_attention_heads": 2,
                "image_size": 8,
                "patch_size": 2,
            },
        )
        model = SiglipModel(config)
        model.gradient_checkpointing_enable()
        keys_before = list(model.state_dict().keys())

        updated = apply_vision_attention_dropout(model.vision_model, 0.1)
        handles = attach_vision_drop_path(model.vision_model, 0.2)

        self.assertEqual(updated, 3)
        self.assertEqual(len(handles), 4)
        self.assertEqual(list(model.state_dict().keys()), keys_before)

        model.train()
        out = model.vision_model(pixel_values=torch.randn(2, 3, 8, 8)).pooler_output
        out.pow(2).mean().backward()
        for param in model.vision_model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        for handle in handles:
            handle.remove()

    def test_attach_vision_drop_path_validation(self):
        vision_model = _tiny_siglip_vision_model(num_hidden_layers=2)
        for bad in (-0.01, 1.0, 2.0, float("nan")):
            with self.subTest(rate=bad), self.assertRaisesRegex(ValueError, "drop_path_rate"):
                attach_vision_drop_path(vision_model, bad)
        with self.assertRaisesRegex(TypeError, "drop_path_rate"):
            attach_vision_drop_path(vision_model, True)


if __name__ == "__main__":
    unittest.main()
