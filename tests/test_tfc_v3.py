import math
import unittest

import torch
from torch.nn import functional as F

from t2c_reid.tfc import (
    TFC_VERSION,
    TFC_VERSION_V3,
    CameraAwareTFCBank,
    CameraAwareTFCLossConfig,
    resolve_tfc_version,
)


def _prcc_bank(**kwargs) -> CameraAwareTFCBank:
    counts = torch.tensor([6, 6, 6])
    pair_counts = torch.tensor([[2, 2, 2], [2, 2, 2], [2, 2, 2]])
    return CameraAwareTFCBank(
        counts,
        pair_counts,
        feature_dim=kwargs.pop("feature_dim", 3),
        head_momentum=kwargs.pop("head_momentum", 0.0),
        tail_momentum=kwargs.pop("tail_momentum", 0.0),
        class_balance_beta=kwargs.pop("class_balance_beta", 0.0),
        **kwargs,
    )


class TFCVersionAndValidationTest(unittest.TestCase):
    def test_resolve_tfc_version_returns_v2_for_legacy_defaults(self):
        self.assertEqual(resolve_tfc_version(), TFC_VERSION)
        self.assertEqual(
            resolve_tfc_version(
                camera_groups=None,
                global_exclude_self_camera=False,
                cross_camera_weighting="learned",
                cross_modal_mode="cosine",
                cross_camera_hard_alpha=2.0,
                cross_modal_temperature=0.07,
            ),
            TFC_VERSION,
        )

    def test_resolve_tfc_version_switches_to_v3_when_any_v3_option_enabled(self):
        cases = [
            {"camera_groups": (0, 0, 1)},
            {"global_exclude_self_camera": True},
            {"cross_camera_weighting": "uniform"},
            {"cross_camera_weighting": "inverse_hard"},
            {"cross_modal_mode": "centered_cosine"},
            {"cross_modal_mode": "infonce"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                self.assertEqual(resolve_tfc_version(**kwargs), TFC_VERSION_V3)

    def test_bank_tfc_version_property_matches_resolve_tfc_version(self):
        v2_bank = _prcc_bank()
        self.assertEqual(v2_bank.tfc_version, TFC_VERSION)

        v3_bank = _prcc_bank(
            camera_groups=(0, 0, 1),
            global_exclude_self_camera=True,
            cross_camera_weighting="inverse_hard",
            cross_modal_mode="infonce",
        )
        self.assertEqual(v3_bank.tfc_version, TFC_VERSION_V3)

    def test_legacy_v2_extra_state_and_state_dict_keys_are_unchanged(self):
        bank = _prcc_bank()
        self.assertEqual(
            bank.get_extra_state(),
            {
                "version": 1,
                "feature_dim": 3,
                "head_momentum": 0.0,
                "tail_momentum": 0.0,
                "class_balance_beta": 0.0,
            },
        )
        state_keys = set(bank.state_dict().keys())
        self.assertNotIn("_camera_group_ids", state_keys)
        self.assertNotIn("_camera_group_one_hot", state_keys)

    def test_v3_state_dict_round_trip_and_mismatch_rejection(self):
        v3_kwargs = dict(
            camera_groups=[0, 0, 1],
            global_exclude_self_camera=True,
            cross_camera_weighting="inverse_hard",
            cross_camera_hard_alpha=3.0,
            cross_modal_mode="infonce",
            cross_modal_temperature=0.1,
        )
        bank = _prcc_bank(**v3_kwargs)
        bank.update(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            torch.tensor([0, 0]),
            torch.tensor([0, 2]),
        )
        restored = _prcc_bank(
            camera_groups=(0, 0, 1),
            global_exclude_self_camera=True,
            cross_camera_weighting="inverse_hard",
            cross_camera_hard_alpha=3.0,
            cross_modal_mode="infonce",
            cross_modal_temperature=0.1,
        )
        restored.load_state_dict(bank.state_dict())
        self.assertTrue(
            torch.equal(restored.visual_global_centers, bank.visual_global_centers)
        )

        # v3 state into v2 bank and v2 state into v3 bank must fail.
        v2_bank = _prcc_bank()
        with self.assertRaises(ValueError):
            v2_bank.load_state_dict(bank.state_dict())
        with self.assertRaises(ValueError):
            restored.load_state_dict(v2_bank.state_dict())

        # Mismatched v3 hyperparameters must fail.
        other_v3 = _prcc_bank(**{**v3_kwargs, "cross_camera_hard_alpha": 2.0})
        with self.assertRaises(ValueError):
            other_v3.load_state_dict(bank.state_dict())

    def test_validation_rejects_invalid_v3_arguments(self):
        invalid_cases = [
            {"camera_groups": (0, 1)},  # wrong length
            {"camera_groups": ()},  # empty
            {"camera_groups": (-1, 0, 1)},  # negative
            {"camera_groups": (False, False, True)},  # bool
            {"camera_groups": (0.0, 0.0, 1.0)},  # float
            {"camera_groups": "001"},  # str is Sequence
            {"global_exclude_self_camera": 1},  # non-bool
            {"cross_camera_weighting": "invalid"},
            {"cross_camera_hard_alpha": -0.1},
            {"cross_camera_hard_alpha": float("nan")},
            {"cross_camera_hard_alpha": float("inf")},
            {"cross_camera_hard_alpha": True},
            {"cross_modal_mode": "invalid"},
            {"cross_modal_temperature": 0.0},
            {"cross_modal_temperature": -0.07},
            {"cross_modal_temperature": float("nan")},
            {"cross_modal_temperature": float("inf")},
            {"cross_modal_temperature": True},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _prcc_bank(**kwargs)

        with self.assertRaises(ValueError):
            resolve_tfc_version(cross_camera_weighting="unknown")
        with self.assertRaises(ValueError):
            resolve_tfc_version(cross_modal_mode="unknown")
        with self.assertRaises(ValueError):
            resolve_tfc_version(camera_groups=())
        with self.assertRaises(ValueError):
            resolve_tfc_version(cross_camera_hard_alpha=-1.0)
        with self.assertRaises(ValueError):
            resolve_tfc_version(cross_modal_temperature=0.0)


class CameraGroupsGlobalCenterTest(unittest.TestCase):
    def test_prcc_camera_groups_produce_exact_50_50_global_center_vs_67_33(self):
        v2_bank = _prcc_bank(feature_dim=2)
        v3_bank = _prcc_bank(feature_dim=2, camera_groups=(0, 0, 1))
        sparse_id_bank = _prcc_bank(feature_dim=2, camera_groups=(10, 10, 20))

        # Cameras A=0 and B=1 share outfit group 0 along [1, 0]; C=2 is group 1 along [0, 1].
        visual = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        text = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        pids = torch.tensor([0, 0, 0])
        cams = torch.tensor([0, 1, 2])

        for bank in (v2_bank, v3_bank, sparse_id_bank):
            bank.update(visual, text, pids, cams)

        expected_v2 = F.normalize(torch.tensor([[2.0 / 3.0, 1.0 / 3.0]]), dim=-1)[0]
        expected_v3 = torch.tensor([2**-0.5, 2**-0.5])

        torch.testing.assert_close(v2_bank.visual_global_centers[0], expected_v2)
        torch.testing.assert_close(v2_bank.text_global_centers[0], expected_v2)
        torch.testing.assert_close(v3_bank.visual_global_centers[0], expected_v3)
        torch.testing.assert_close(v3_bank.text_global_centers[0], expected_v3)
        torch.testing.assert_close(sparse_id_bank.visual_global_centers[0], expected_v3)

    def test_hierarchical_group_then_camera_mean_with_partial_and_full_coverage(self):
        bank = _prcc_bank(feature_dim=3, camera_groups=(0, 0, 1))
        e0 = torch.tensor([[1.0, 0.0, 0.0]])
        e1 = torch.tensor([[0.0, 1.0, 0.0]])
        e2 = torch.tensor([[0.0, 0.0, 1.0]])

        # Only group 0 cameras initialized -> equal mean of A and B.
        bank.update(e0, e0, torch.tensor([0]), torch.tensor([0]))
        bank.update(e1, e1, torch.tensor([0]), torch.tensor([1]))
        expected_ab = F.normalize(torch.tensor([[0.5, 0.5, 0.0]]), dim=-1)[0]
        torch.testing.assert_close(bank.visual_global_centers[0], expected_ab)

        # Now add group 1 camera C -> 0.5 * ((e0 + e1) / 2) + 0.5 * e2 = [0.25, 0.25, 0.5].
        bank.update(e2, e2, torch.tensor([0]), torch.tensor([2]))
        expected_abc = F.normalize(torch.tensor([[0.25, 0.25, 0.5]]), dim=-1)[0]
        torch.testing.assert_close(bank.visual_global_centers[0], expected_abc)
        torch.testing.assert_close(bank.text_global_centers[0], expected_abc)

        # Partial coverage on identity 1: only camera A (group 0) and C (group 1).
        bank.update(e0, e0, torch.tensor([1]), torch.tensor([0]))
        bank.update(e2, e2, torch.tensor([1]), torch.tensor([2]))
        expected_ac = F.normalize(torch.tensor([[0.5, 0.0, 0.5]]), dim=-1)[0]
        torch.testing.assert_close(bank.visual_global_centers[1], expected_ac)

    def test_update_window_rollback_restores_grouped_global_centers(self):
        bank = _prcc_bank(feature_dim=3, camera_groups=(0, 0, 1))
        bank.update(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            torch.tensor([0, 0]),
            torch.tensor([0, 2]),
        )
        before_global = bank.visual_global_centers.clone()

        bank.begin_update_window()
        bank.update(
            torch.tensor([[0.0, 1.0, 0.0]]),
            torch.tensor([[0.0, 1.0, 0.0]]),
            torch.tensor([0]),
            torch.tensor([1]),
        )
        self.assertFalse(torch.allclose(bank.visual_global_centers, before_global))

        bank.rollback_update_window()
        self.assertTrue(torch.equal(bank.visual_global_centers, before_global))


class GlobalExcludeSelfCameraTest(unittest.TestCase):
    def test_exclude_self_group_has_zero_same_outfit_leak(self):
        bank = _prcc_bank(
            feature_dim=3,
            camera_groups=(0, 0, 1),
            global_exclude_self_camera=True,
        )
        # Identity 0: A=[1,0,0], B=[0,1,0], C=[0,0,1].
        visual_init = torch.eye(3)
        text_init = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        bank.update(
            visual_init,
            text_init,
            torch.tensor([0, 0, 0]),
            torch.tensor([0, 1, 2]),
        )
        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=1.0,
            cross_modal_weight=0.0,
            cross_camera_weight=0.0,
            transfer_reg_weight=0.0,
        )

        # Sample from camera A (group 0) must target camera C (group 1) ONLY.
        query = torch.tensor([[0.6, 0.8, 0.0]], requires_grad=True)
        breakdown_a = bank.loss(
            query, query.detach(), torch.tensor([0]), torch.tensor([0]), beta=0.0, config=config
        )
        # Target is C=[0,0,1], orthogonal to query=[0.6,0.8,0] -> cosine=0 -> loss=1.0.
        torch.testing.assert_close(breakdown_a.global_center, torch.tensor(1.0))

        # Mutating same-group camera B prototype must have ZERO effect on sample A's L_global.
        with torch.no_grad():
            bank.visual_local_centers[0, 1] = F.normalize(
                torch.tensor([[0.6, 0.8, 0.0]]), dim=-1
            )[0]
        breakdown_a_after = bank.loss(
            query, query.detach(), torch.tensor([0]), torch.tensor([0]), beta=0.0, config=config
        )
        torch.testing.assert_close(breakdown_a_after.global_center, torch.tensor(1.0))

        # Sample from camera C (group 1) must target equal average of A and B (zero C leak).
        with torch.no_grad():
            bank.visual_local_centers[0, 1] = torch.tensor([0.0, 1.0, 0.0])
            bank.visual_local_centers[0, 2] = torch.tensor([0.0, 0.0, 1.0])
        query_c = torch.tensor([[0.0, 0.0, 1.0]], requires_grad=True)
        breakdown_c = bank.loss(
            query_c,
            query_c.detach(),
            torch.tensor([0]),
            torch.tensor([2]),
            beta=0.0,
            config=config,
        )
        # Target is l2_norm([0.5, 0.5, 0.0]), orthogonal to query_c=[0,0,1] -> loss=1.0.
        torch.testing.assert_close(breakdown_c.global_center, torch.tensor(1.0))

        # With beta > 0, check fused other-group prototype for camera A -> C's fused prototype.
        beta = 0.5
        expected_c_proto = F.normalize(
            (bank.visual_local_centers[0, 2] + beta * bank.text_local_centers[0, 2]).unsqueeze(0),
            dim=-1,
        )[0]
        query_b = F.normalize(torch.tensor([[0.2, 0.7, 0.6]]), dim=-1)
        breakdown_b = bank.loss(
            query_b,
            query_b,
            torch.tensor([0]),
            torch.tensor([1]),
            beta=beta,
            config=config,
        )
        expected_loss_b = 1.0 - torch.sum(query_b[0] * expected_c_proto)
        torch.testing.assert_close(breakdown_b.global_center, expected_loss_b)

    def test_exclude_self_camera_without_groups_excludes_only_self_camera(self):
        bank = _prcc_bank(
            feature_dim=3,
            camera_groups=None,
            global_exclude_self_camera=True,
        )
        bank.update(
            torch.eye(3),
            torch.eye(3),
            torch.tensor([0, 0, 0]),
            torch.tensor([0, 1, 2]),
        )
        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=1.0,
            cross_modal_weight=0.0,
            cross_camera_weight=0.0,
            transfer_reg_weight=0.0,
        )
        query = torch.tensor([[1.0, 0.0, 0.0]])
        breakdown = bank.loss(
            query, query, torch.tensor([0]), torch.tensor([0]), beta=0.0, config=config
        )
        # Other cameras are 1 and 2 -> target l2_norm([0, 0.5, 0.5]), orthogonal to [1,0,0].
        torch.testing.assert_close(breakdown.global_center, torch.tensor(1.0))

        query_aligned = F.normalize(torch.tensor([[0.0, 1.0, 1.0]]), dim=-1)
        breakdown_aligned = bank.loss(
            query_aligned,
            query_aligned,
            torch.tensor([0]),
            torch.tensor([0]),
            beta=0.0,
            config=config,
        )
        torch.testing.assert_close(breakdown_aligned.global_center, torch.tensor(0.0), atol=1e-6, rtol=0.0)

    def test_exclude_self_group_uses_hierarchical_mean_across_other_groups(self):
        bank = CameraAwareTFCBank(
            torch.tensor([4]),
            torch.tensor([[1, 1, 1, 1]]),
            feature_dim=4,
            head_momentum=0.0,
            tail_momentum=0.0,
            class_balance_beta=0.0,
            camera_groups=(0, 0, 1, 2),
            global_exclude_self_camera=True,
        )
        bank.update(
            torch.eye(4),
            torch.eye(4),
            torch.tensor([0, 0, 0, 0]),
            torch.tensor([0, 1, 2, 3]),
        )
        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=1.0,
            cross_modal_weight=0.0,
            cross_camera_weight=0.0,
            transfer_reg_weight=0.0,
        )
        # Sample from camera 3 (group 2): other groups are group 0 ({0, 1}) and group 1 ({2}).
        # Hierarchical target = l2_norm([0.25, 0.25, 0.5, 0.0]).
        expected_target = F.normalize(torch.tensor([[0.25, 0.25, 0.5, 0.0]]), dim=-1)[0]
        query = F.normalize(torch.tensor([[0.3, 0.4, 0.5, 0.6]]), dim=-1)
        breakdown = bank.loss(
            query, query, torch.tensor([0]), torch.tensor([3]), beta=0.0, config=config
        )
        expected_loss = 1.0 - torch.sum(query[0] * expected_target)
        torch.testing.assert_close(breakdown.global_center, expected_loss)

    def test_sparse_coverage_masks_unqualified_samples_and_returns_zero_when_none(self):
        bank = _prcc_bank(
            feature_dim=3,
            camera_groups=(0, 0, 1),
            global_exclude_self_camera=True,
        )
        # Identity 0 has only group 0 cameras A and B (no other group yet).
        bank.update(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            torch.tensor([0, 0]),
            torch.tensor([0, 1]),
        )
        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=1.0,
            cross_modal_weight=0.0,
            cross_camera_weight=0.0,
            transfer_reg_weight=0.0,
        )

        # Case 1: NO sample in batch has an initialized other-group camera -> exact 0 loss & 0 grad.
        q_none = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], requires_grad=True)
        breakdown_none = bank.loss(
            q_none,
            q_none.detach(),
            torch.tensor([0, 0]),
            torch.tensor([0, 1]),
            beta=0.0,
            config=config,
        )
        self.assertEqual(float(breakdown_none.global_center.detach()), 0.0)
        breakdown_none.total.backward()
        self.assertTrue(torch.equal(q_none.grad, torch.zeros_like(q_none)))

        # Case 2: Identity 1 has cameras A and C; Identity 0 still only has A and B.
        bank.update(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            torch.tensor([1, 1]),
            torch.tensor([0, 2]),
        )
        q_mixed = torch.tensor([[0.6, 0.8, 0.0], [0.6, 0.8, 0.0]], requires_grad=True)
        breakdown_mixed = bank.loss(
            q_mixed,
            q_mixed.detach(),
            torch.tensor([0, 1]),
            torch.tensor([0, 0]),
            beta=0.0,
            config=config,
        )
        breakdown_mixed.total.backward()
        # Sample 0 (ID 0, cam A) has no other-group center -> 0 grad; sample 1 targets C=[0,0,1].
        torch.testing.assert_close(breakdown_mixed.global_center.detach(), torch.tensor(1.0))
        self.assertTrue(torch.equal(q_mixed.grad[0], torch.zeros(3)))
        self.assertGreater(float(q_mixed.grad[1].abs().sum()), 0.0)


class CrossCameraWeightingTest(unittest.TestCase):
    def _orthogonal_bank(self, **kwargs) -> CameraAwareTFCBank:
        # 2 IDs x 3 cameras = 6 orthogonal prototypes in R^6.
        bank = CameraAwareTFCBank(
            torch.tensor([3, 3]),
            torch.ones(2, 3, dtype=torch.long),
            feature_dim=6,
            head_momentum=0.0,
            tail_momentum=0.0,
            class_balance_beta=0.0,
            **kwargs,
        )
        prototypes = torch.eye(6)
        bank.update(
            prototypes,
            prototypes,
            torch.tensor([0, 0, 0, 1, 1, 1]),
            torch.tensor([0, 1, 2, 0, 1, 2]),
        )
        return bank

    def test_uniform_weighting_matches_l_out_oracle_and_zero_transfer_reg(self):
        bank = self._orthogonal_bank(cross_camera_weighting="uniform")
        tau = 0.07
        scores = torch.tensor([[0.0, 0.8, 0.4, 0.1, -0.1, 0.0]], requires_grad=True)
        loss, coverage = bank._cross_camera_loss(
            scores,
            torch.tensor([0]),
            torch.tensor([0]),
            torch.ones(1),
            beta=0.0,
            temperature=tau,
        )
        grad, transfer_grad = torch.autograd.grad(
            loss, (scores, bank.camera_transfer_logits)
        )

        # Analytical SupCon L_out oracle with uniform weights [0.5, 0.5].
        s_pos = scores.detach()[0, 1:3].double() / tau
        s_neg = scores.detach()[0, 3:].double() / tau
        log_n = torch.logsumexp(s_neg, dim=0)
        weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
        expected_loss = (weights * torch.logaddexp(torch.zeros_like(s_pos), log_n - s_pos)).sum()
        expected_pos_grad = -weights * torch.sigmoid(log_n - s_pos) / tau
        expected_neg_grad = (
            (weights * torch.sigmoid(log_n - s_pos)).sum()
            * torch.softmax(s_neg, dim=0)
            / tau
        )

        self.assertEqual(float(coverage), 1.0)
        torch.testing.assert_close(loss.double(), expected_loss, atol=1e-5, rtol=1e-5)
        self.assertEqual(float(grad[0, 0]), 0.0)
        torch.testing.assert_close(
            grad[0, 1:3].double(), expected_pos_grad, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            grad[0, 3:].double(), expected_neg_grad, atol=1e-5, rtol=1e-5
        )
        self.assertTrue((grad[0, 1:3] < 0.0).all())
        self.assertTrue((grad[0, 3:] > 0.0).all())
        self.assertEqual(float(transfer_grad.abs().sum()), 0.0)
        self.assertEqual(float(bank.transfer_regularization().detach()), 0.0)

    def test_uniform_weighting_balances_groups_when_camera_groups_set(self):
        # 4 cameras with groups (0, 0, 0, 1), 2 identities -> 8 orthogonal prototypes.
        bank = CameraAwareTFCBank(
            torch.tensor([4, 4]),
            torch.ones(2, 4, dtype=torch.long),
            feature_dim=8,
            head_momentum=0.0,
            tail_momentum=0.0,
            class_balance_beta=0.0,
            camera_groups=(0, 0, 0, 1),
            cross_camera_weighting="uniform",
        )
        prototypes = torch.eye(8)
        bank.update(
            prototypes,
            prototypes,
            torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
            torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
        )
        # Sample from camera 0 (group 0): positives are cams 1, 2 (group 0) and cam 3 (group 1).
        # Group-balanced weights must be [0.25, 0.25, 0.50].
        tau = 0.5
        scores = torch.tensor(
            [[0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]], requires_grad=True
        )
        loss, _ = bank._cross_camera_loss(
            scores,
            torch.tensor([0]),
            torch.tensor([0]),
            torch.ones(1),
            beta=0.0,
            temperature=tau,
        )
        (grad,) = torch.autograd.grad(loss, (scores,))
        # All three positives share the same score 0.5, so gradient ratios equal exact weight ratios!
        torch.testing.assert_close(grad[0, 1], grad[0, 2])
        torch.testing.assert_close(grad[0, 3], 2.0 * grad[0, 1])

    def test_inverse_hard_weighting_upweights_hard_positive_and_gives_stronger_gradient(self):
        alpha = 2.0
        tau = 0.07
        hard_bank = self._orthogonal_bank(
            cross_camera_weighting="inverse_hard", cross_camera_hard_alpha=alpha
        )
        uniform_bank = self._orthogonal_bank(cross_camera_weighting="uniform")

        # Prototype 1 is easy positive (cos=0.8), prototype 2 is hard positive (cos=0.4).
        scores_hard = torch.tensor([[0.0, 0.8, 0.4, 0.0, 0.0, 0.0]], requires_grad=True)
        loss_hard, cov_hard = hard_bank._cross_camera_loss(
            scores_hard,
            torch.tensor([0]),
            torch.tensor([0]),
            torch.ones(1),
            beta=0.0,
            temperature=tau,
        )
        grad_hard, transfer_grad = torch.autograd.grad(
            loss_hard, (scores_hard, hard_bank.camera_transfer_logits)
        )

        scores_unif = scores_hard.detach().clone().requires_grad_(True)
        loss_unif, _ = uniform_bank._cross_camera_loss(
            scores_unif,
            torch.tensor([0]),
            torch.tensor([0]),
            torch.ones(1),
            beta=0.0,
            temperature=tau,
        )
        (grad_unif,) = torch.autograd.grad(loss_unif, (scores_unif,))

        # Exact analytical oracle for inverse_hard weights and gradients.
        raw_pos = torch.tensor([0.8, 0.4], dtype=torch.float64)
        weights = torch.softmax(-alpha * raw_pos, dim=0)
        self.assertGreater(float(weights[1]), float(weights[0]))

        s_pos = raw_pos / tau
        s_neg = torch.zeros(3, dtype=torch.float64)
        log_n = torch.logsumexp(s_neg, dim=0)
        expected_loss = (weights * torch.logaddexp(torch.zeros_like(s_pos), log_n - s_pos)).sum()
        expected_pos_grad = -weights * torch.sigmoid(log_n - s_pos) / tau
        expected_neg_grad = (
            (weights * torch.sigmoid(log_n - s_pos)).sum()
            * torch.softmax(s_neg, dim=0)
            / tau
        )

        self.assertEqual(float(cov_hard), 1.0)
        torch.testing.assert_close(loss_hard.double(), expected_loss, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            grad_hard[0, 1:3].double(), expected_pos_grad, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            grad_hard[0, 3:].double(), expected_neg_grad, atol=1e-5, rtol=1e-5
        )

        # Gradient signs: self == 0, positives < 0, negatives > 0.
        self.assertEqual(float(grad_hard[0, 0]), 0.0)
        self.assertTrue((grad_hard[0, 1:3] < 0.0).all())
        self.assertTrue((grad_hard[0, 3:] > 0.0).all())

        # Hard positive (index 2) gets strictly stronger gradient magnitude than easy positive (index 1),
        # AND strictly stronger than uniform weighting!
        self.assertGreater(abs(float(grad_hard[0, 2])), abs(float(grad_hard[0, 1])))
        self.assertGreater(abs(float(grad_hard[0, 2])), abs(float(grad_unif[0, 2])))
        self.assertLess(abs(float(grad_hard[0, 1])), abs(float(grad_unif[0, 1])))

        # Zero transfer regularization and zero transfer logit gradient.
        self.assertEqual(float(transfer_grad.abs().sum()), 0.0)
        self.assertEqual(float(hard_bank.transfer_regularization().detach()), 0.0)

    def test_inverse_hard_alpha_zero_matches_uniform(self):
        hard_zero = self._orthogonal_bank(
            cross_camera_weighting="inverse_hard", cross_camera_hard_alpha=0.0
        )
        uniform = self._orthogonal_bank(cross_camera_weighting="uniform")
        scores_a = torch.tensor([[0.1, 0.9, 0.2, -0.3, 0.0, 0.4]], requires_grad=True)
        scores_b = scores_a.detach().clone().requires_grad_(True)

        loss_a, cov_a = hard_zero._cross_camera_loss(
            scores_a, torch.tensor([0]), torch.tensor([0]), torch.ones(1), 0.0, 0.07
        )
        loss_b, cov_b = uniform._cross_camera_loss(
            scores_b, torch.tensor([0]), torch.tensor([0]), torch.ones(1), 0.0, 0.07
        )
        loss_a.backward()
        loss_b.backward()

        torch.testing.assert_close(loss_a, loss_b)
        torch.testing.assert_close(cov_a, cov_b)
        torch.testing.assert_close(scores_a.grad, scores_b.grad)

    def test_single_positive_matches_v2_and_extreme_scores_stay_finite(self):
        # 2 cameras -> exactly 1 cross-camera positive per sample, so L_out == v2 L_in.
        counts = torch.tensor([2, 2])
        pair_counts = torch.ones(2, 2, dtype=torch.long)
        banks = {
            mode: CameraAwareTFCBank(
                counts,
                pair_counts,
                feature_dim=4,
                head_momentum=0.0,
                tail_momentum=0.0,
                class_balance_beta=0.0,
                cross_camera_weighting=mode,
            )
            for mode in ("learned", "uniform", "inverse_hard")
        }
        for bank in banks.values():
            bank.update(
                torch.eye(4),
                torch.eye(4),
                torch.tensor([0, 0, 1, 1]),
                torch.tensor([0, 1, 0, 1]),
            )

        base_scores = torch.tensor([[0.1, 0.6, -0.2, 0.3]])
        losses = {}
        grads = {}
        for mode, bank in banks.items():
            inp = base_scores.clone().requires_grad_(True)
            loss, _ = bank._cross_camera_loss(
                inp, torch.tensor([0]), torch.tensor([0]), torch.ones(1), 0.0, 0.1
            )
            loss.backward()
            losses[mode] = loss.detach()
            grads[mode] = inp.grad.clone()

        torch.testing.assert_close(losses["uniform"], losses["learned"])
        torch.testing.assert_close(losses["inverse_hard"], losses["learned"])
        torch.testing.assert_close(grads["uniform"], grads["learned"])
        torch.testing.assert_close(grads["inverse_hard"], grads["learned"])

        # Extreme scores under uniform and inverse_hard must remain finite with finite grads.
        for mode in ("uniform", "inverse_hard"):
            bank = self._orthogonal_bank(cross_camera_weighting=mode)
            for neg_score in (-1000.0, 1000.0):
                with self.subTest(mode=mode, neg_score=neg_score):
                    inp = torch.tensor(
                        [[0.0, 2.0, -2.0, neg_score, neg_score, neg_score]],
                        requires_grad=True,
                    )
                    loss, _ = bank._cross_camera_loss(
                        inp,
                        torch.tensor([0]),
                        torch.tensor([0]),
                        torch.ones(1),
                        beta=0.0,
                        temperature=1.0,
                    )
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(torch.isfinite(inp.grad).all())
                    self.assertEqual(float(inp.grad[0, 0]), 0.0)
                    self.assertTrue((inp.grad[0, 1:3] <= 0.0).all())
                    self.assertTrue((inp.grad[0, 3:] >= 0.0).all())


class CrossModalModeTest(unittest.TestCase):
    def test_cosine_mode_preserves_v2_local_text_target(self):
        bank = _prcc_bank(feature_dim=2, cross_modal_mode="cosine")
        bank.update(
            torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([0, 0]),
            torch.tensor([0, 1]),
        )
        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=0.0,
            cross_modal_weight=1.0,
            cross_camera_weight=0.0,
            transfer_reg_weight=0.0,
        )
        visual = torch.tensor([[1.0, 0.0]])
        # Camera 0 local text is [1, 0] -> cosine distance 0.0 (global text is [1/sqrt2, 1/sqrt2]).
        breakdown = bank.loss(
            visual, visual, torch.tensor([0]), torch.tensor([0]), beta=0.0, config=config
        )
        torch.testing.assert_close(breakdown.cross_modal, torch.tensor(0.0), atol=1e-6, rtol=0.0)

    def test_centered_cosine_removes_shared_constant_text_offset(self):
        # Compare clean orthogonal ID directions vs the same directions plus a huge shared offset.
        clean_bank = _prcc_bank(feature_dim=3, cross_modal_mode="centered_cosine")
        offset_bank = _prcc_bank(feature_dim=3, cross_modal_mode="centered_cosine")
        cosine_bank = _prcc_bank(feature_dim=3, cross_modal_mode="cosine")

        shared_cone = torch.tensor([5.0, 0.0, 0.0])
        directions = torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [0.0, -0.5, math.sqrt(3.0) / 2.0],
                [0.0, -0.5, -math.sqrt(3.0) / 2.0],
            ]
        )
        # Because directions have zero mean and equal norm orthogonal to shared_cone,
        # normalizing (shared_cone + directions) preserves the exact centered unit directions!
        offset_texts = F.normalize(shared_cone.unsqueeze(0) + directions, dim=-1)
        # Confirm offset_texts genuinely has a large shared mean vector norm (> 0.95).
        self.assertGreater(float(offset_texts.mean(dim=0).norm()), 0.95)

        pids = torch.tensor([0, 1, 2])
        cams = torch.tensor([0, 0, 0])
        dummy_visual = torch.eye(3)
        clean_bank.update(dummy_visual, directions, pids, cams)
        offset_bank.update(dummy_visual, offset_texts, pids, cams)
        cosine_bank.update(dummy_visual, offset_texts, pids, cams)

        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=0.0,
            cross_modal_weight=1.0,
            cross_camera_weight=0.0,
            transfer_reg_weight=0.0,
        )
        v_base = F.normalize(
            torch.tensor([[0.5, 0.6, -0.2], [-0.4, -0.3, 0.8], [0.7, -0.2, -0.5]]), dim=-1
        )
        v_clean = v_base.clone().requires_grad_(True)
        v_offset = v_base.clone().requires_grad_(True)
        v_cosine = v_base.clone().requires_grad_(True)

        loss_clean = clean_bank.loss(v_clean.detach(), v_clean, pids, cams, 0.0, config).cross_modal
        loss_offset = offset_bank.loss(v_offset.detach(), v_offset, pids, cams, 0.0, config).cross_modal
        loss_cosine = cosine_bank.loss(v_cosine.detach(), v_cosine, pids, cams, 0.0, config).cross_modal
        loss_clean.backward()
        loss_offset.backward()
        loss_cosine.backward()

        torch.testing.assert_close(loss_offset, loss_clean, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v_offset.grad, v_clean.grad, atol=1e-5, rtol=1e-5)
        # Plain cosine is pulled along the shared cone axis (dim 0), whereas centered_cosine has zero
        # direct alignment pull along dim 0 (except tangent projection of visual normalization).
        self.assertFalse(torch.allclose(loss_cosine, loss_clean))

    def test_centered_cosine_handles_single_id_and_identical_text_centers(self):
        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=0.0,
            cross_modal_weight=1.0,
            cross_camera_weight=0.0,
            transfer_reg_weight=0.0,
        )
        # Only 1 initialized ID -> returns exact 0.0.
        bank = _prcc_bank(feature_dim=3, cross_modal_mode="centered_cosine")
        bank.update(
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([0]),
            torch.tensor([0]),
        )
        v1 = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
        b1 = bank.loss(v1.detach(), v1, torch.tensor([0]), torch.tensor([0]), 0.0, config)
        self.assertEqual(float(b1.cross_modal.detach()), 0.0)
        b1.total.backward()
        self.assertTrue(torch.equal(v1.grad, torch.zeros_like(v1)))

        # 2 initialized IDs with identical text prototypes -> finite, no NaN (eps=1e-6).
        bank.update(
            torch.tensor([[0.0, 1.0, 0.0]]),
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([1]),
            torch.tensor([0]),
        )
        v2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], requires_grad=True)
        b2 = bank.loss(
            v2.detach(), v2, torch.tensor([0, 1]), torch.tensor([0, 0]), 0.0, config
        )
        b2.total.backward()
        self.assertTrue(torch.isfinite(b2.cross_modal))
        self.assertTrue(torch.isfinite(v2.grad).all())

    def test_infonce_matches_ce_with_sparse_ids_and_repels_other_identities(self):
        # 4 IDs total; initialize only non-contiguous IDs 1 and 3 with unequal counts.
        bank = CameraAwareTFCBank(
            torch.tensor([10, 10, 2, 2]),
            torch.tensor([[10, 0], [10, 0], [2, 0], [2, 0]]),
            feature_dim=3,
            head_momentum=0.0,
            tail_momentum=0.0,
            class_balance_beta=0.9,
            cross_modal_mode="infonce",
            cross_modal_temperature=0.1,
        )
        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=0.0,
            cross_modal_weight=1.0,
            cross_camera_weight=0.0,
            transfer_reg_weight=0.0,
        )

        # With only 1 initialized ID -> exact 0.0.
        bank.update(
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([1]),
            torch.tensor([0]),
        )
        v_single = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
        loss_single = bank.loss(
            v_single.detach(),
            v_single,
            torch.tensor([1]),
            torch.tensor([0]),
            0.0,
            config,
        ).cross_modal
        self.assertEqual(float(loss_single.detach()), 0.0)

        # Initialize ID 3 as well -> 2 initialized IDs [1, 3].
        t1 = torch.tensor([1.0, 0.0, 0.0])
        t3 = torch.tensor([0.0, 1.0, 0.0])
        bank.update(
            torch.tensor([[0.0, 1.0, 0.0]]),
            t3.unsqueeze(0),
            torch.tensor([3]),
            torch.tensor([0]),
        )

        # Batch queries ID 3 first, then ID 1 (reversed order tests target remapping!).
        visual = F.normalize(
            torch.tensor([[0.3, 0.7, 0.2], [0.6, 0.5, -0.1]]), dim=-1
        ).requires_grad_(True)
        pids = torch.tensor([3, 1])
        cams = torch.tensor([0, 0])
        breakdown = bank.loss(visual.detach(), visual, pids, cams, 0.0, config)
        breakdown.total.backward()

        # Reference CE over initialized text prototypes [t1, t3] with mapped targets [1, 0].
        text_init = torch.stack((t1, t3), dim=0)
        ref_logits = (F.normalize(visual.detach(), dim=-1) @ text_init.T) / 0.1
        ref_per_sample = F.cross_entropy(ref_logits, torch.tensor([1, 0]), reduction="none")
        weights = bank.class_weights[pids]
        ref_loss = (ref_per_sample * weights).sum() / weights.sum()
        torch.testing.assert_close(breakdown.cross_modal.detach(), ref_loss)

        # Inter-ID repulsion check: for sample 0 (ID 3, target t3), moving along -grad
        # must pull toward t3 (grad @ t3 < 0) and push AWAY from t1 (grad @ t1 > 0)!
        self.assertLess(float(visual.grad[0] @ t3), 0.0)
        self.assertGreater(float(visual.grad[0] @ t1), 0.0)
        # And symmetrically for sample 1 (ID 1, target t1):
        self.assertLess(float(visual.grad[1] @ t1), 0.0)
        self.assertGreater(float(visual.grad[1] @ t3), 0.0)


class TFCv3AutocastFP32Test(unittest.TestCase):
    def test_all_v3_features_stay_fp32_under_autocast(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        generator = torch.Generator().manual_seed(17)
        init_visual = F.normalize(torch.randn(9, 16, generator=generator), dim=-1)
        init_text = F.normalize(torch.randn(9, 16, generator=generator), dim=-1)
        init_pids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
        init_cams = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2])

        batch_retrieval = F.normalize(torch.randn(6, 16, generator=generator), dim=-1)
        batch_visual = F.normalize(torch.randn(6, 16, generator=generator), dim=-1)
        batch_pids = torch.tensor([0, 0, 1, 1, 2, 2])
        batch_cams = torch.tensor([0, 2, 1, 2, 0, 1])

        config = CameraAwareTFCLossConfig(
            local_weight=0.0,
            global_weight=0.5,
            cross_modal_weight=0.25,
            cross_camera_weight=1.0,
            contrast_temperature=0.07,
            transfer_reg_weight=0.01,
        )
        expected_fields = {
            "local",
            "global_center",
            "cross_modal",
            "cross_camera",
            "transfer_regularization",
            "cross_camera_coverage",
            "config",
        }

        for device in devices:
            dtypes = [torch.bfloat16] if device == "cpu" else [torch.float16]
            if device == "cuda" and torch.cuda.is_bf16_supported():
                dtypes.append(torch.bfloat16)
            for dtype in dtypes:
                for weighting in ("uniform", "inverse_hard"):
                    for cm_mode in ("centered_cosine", "infonce"):
                        with self.subTest(
                            device=device,
                            dtype=dtype,
                            weighting=weighting,
                            cm_mode=cm_mode,
                        ):
                            kwargs = dict(
                                feature_dim=16,
                                camera_groups=(0, 0, 1),
                                global_exclude_self_camera=True,
                                cross_camera_weighting=weighting,
                                cross_camera_hard_alpha=2.0,
                                cross_modal_mode=cm_mode,
                                cross_modal_temperature=0.07,
                            )
                            ref_bank = _prcc_bank(**kwargs).to(device)
                            ac_bank = _prcc_bank(**kwargs).to(device)

                            iv = init_visual.to(device)
                            it = init_text.to(device)
                            ip = init_pids.to(device)
                            ic = init_cams.to(device)
                            bp = batch_pids.to(device)
                            bc = batch_cams.to(device)

                            ref_bank.update(iv, it, ip, ic)
                            ref_r = batch_retrieval.to(device).clone().requires_grad_(True)
                            ref_v = batch_visual.to(device).clone().requires_grad_(True)
                            ref_bd = ref_bank.loss(ref_r, ref_v, bp, bc, beta=0.1, config=config)
                            ref_bd.total.backward()

                            ac_r = batch_retrieval.to(device).clone().requires_grad_(True)
                            ac_v = batch_visual.to(device).clone().requires_grad_(True)
                            with torch.autocast(device_type=device, dtype=dtype):
                                ac_bank.update(iv, it, ip, ic)
                                ac_bd = ac_bank.loss(ac_r, ac_v, bp, bc, beta=0.1, config=config)
                            ac_bd.total.backward()

                            # Breakdown field contract stays identical.
                            self.assertEqual(set(ac_bd.__dataclass_fields__), expected_fields)

                            # Prototype buffers and all losses stay strictly FP32.
                            self.assertEqual(ac_bank.visual_local_centers.dtype, torch.float32)
                            self.assertEqual(ac_bank.visual_global_centers.dtype, torch.float32)
                            self.assertEqual(ac_bank.text_global_centers.dtype, torch.float32)
                            self.assertEqual(ac_bd.local.dtype, torch.float32)
                            self.assertEqual(ac_bd.global_center.dtype, torch.float32)
                            self.assertEqual(ac_bd.cross_modal.dtype, torch.float32)
                            self.assertEqual(ac_bd.cross_camera.dtype, torch.float32)
                            self.assertEqual(ac_bd.transfer_regularization.dtype, torch.float32)
                            self.assertEqual(ac_bd.total.dtype, torch.float32)

                            # Exact parity with pure FP32 reference!
                            torch.testing.assert_close(
                                ac_bank.visual_global_centers, ref_bank.visual_global_centers
                            )
                            torch.testing.assert_close(ac_bd.global_center, ref_bd.global_center)
                            torch.testing.assert_close(ac_bd.cross_modal, ref_bd.cross_modal)
                            torch.testing.assert_close(ac_bd.cross_camera, ref_bd.cross_camera)
                            torch.testing.assert_close(ac_bd.total, ref_bd.total)
                            torch.testing.assert_close(ac_r.grad, ref_r.grad)
                            torch.testing.assert_close(ac_v.grad, ref_v.grad)
                            self.assertTrue(torch.isfinite(ac_r.grad).all())
                            self.assertTrue(torch.isfinite(ac_v.grad).all())

                            # Low-precision input tensors inside autocast also produce finite FP32 losses.
                            low_r = batch_retrieval.to(device=device, dtype=dtype).requires_grad_(True)
                            low_v = batch_visual.to(device=device, dtype=dtype).requires_grad_(True)
                            with torch.autocast(device_type=device, dtype=dtype):
                                low_bd = ac_bank.loss(low_r, low_v, bp, bc, beta=0.1, config=config)
                            low_bd.total.backward()
                            self.assertEqual(low_bd.total.dtype, torch.float32)
                            self.assertTrue(torch.isfinite(low_bd.total))
                            self.assertTrue(torch.isfinite(low_r.grad).all())
                            self.assertTrue(torch.isfinite(low_v.grad).all())


if __name__ == "__main__":
    unittest.main()
