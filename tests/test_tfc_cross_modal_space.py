from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from scripts.train import _validate_checkpoint_metadata
from t2c_reid.jobs.siglip2_reid import build_training_job
from t2c_reid.training import (
    Stage2LossConfig,
    Stage2LossInputs,
    TrainingBatch,
    stage2_loss_breakdown,
)
from tests.test_siglip2_reid_job import (
    TrainBatchReporterRecorder,
    _build_market_fixture,
    _load_fake_siglip2,
    _training_config,
)
from tests.test_training import TFCCenterBank, _training_model


class TFCCrossModalSpaceTest(unittest.TestCase):
    def test_pre_neck_changes_only_direct_alignment_and_bypasses_head_gradient(self):
        head = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        model = _training_model(beta=0.1, feature_head=head)
        classifier = torch.nn.Linear(2, 2, bias=False)
        images = torch.tensor(
            [[1.0, 0.2], [0.8, 0.3], [0.1, 1.0], [0.3, 0.9]],
            requires_grad=True,
        )
        batch = TrainingBatch(
            images, torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1])
        )
        losses = {}
        banks = {}
        for space in ("post_neck", "pre_neck"):
            bank = TFCCenterBank(2, 2, 0.5)
            losses[space] = stage2_loss_breakdown(
                model,
                batch,
                Stage2LossInputs(
                    classifier,
                    bank,
                    torch.eye(2),
                    Stage2LossConfig(tfc_cross_modal_space=space),
                ),
            )
            banks[space] = bank
        before, after = losses["post_neck"], losses["pre_neck"]
        self.assertLess(after.tfc_cross_modal.item(), before.tfc_cross_modal.item())
        for field in (
            "identity",
            "triplet",
            "alignment",
            "tfc_local",
            "tfc_global",
            "tfc_cross_camera",
            "tfc_transfer_regularization",
        ):
            torch.testing.assert_close(getattr(before, field), getattr(after, field))
        for name, value in banks["post_neck"].state_dict().items():
            torch.testing.assert_close(value, banks["pre_neck"].state_dict()[name])
        image_grad, head_grad = torch.autograd.grad(
            after.tfc_cross_modal, (images, head.weight), allow_unused=True
        )
        self.assertGreater(image_grad.norm().item(), 0.0)
        self.assertIsNone(head_grad)
        head_grad = torch.autograd.grad(before.tfc_cross_modal, head.weight)[0]
        self.assertGreater(head_grad.norm().item(), 0.0)

    def test_space_is_validated(self):
        with self.assertRaisesRegex(ValueError, "tfc_cross_modal_space"):
            Stage2LossConfig(tfc_cross_modal_space="typo")

    def test_pre_neck_configuration_reaches_job_and_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_market_fixture(Path(tmp))
            config = replace(_training_config(root), tfc_cross_modal_space="pre_neck")
            job = build_training_job(config, siglip2_loader=_load_fake_siglip2)
            self.assertEqual(
                job.checkpoint_metadata["tfc_cross_modal_space"], "pre_neck"
            )
            self.assertEqual(
                job.stage_metadata.get("tfc_cross_modal_space"), "pre_neck"
            )
            self.assertTrue(
                torch.isfinite(
                    torch.tensor(
                        job.train_one_epoch(1, TrainBatchReporterRecorder())["loss"]
                    )
                )
            )
            self.assertEqual(
                job.checkpoint_metadata["tfc_version"], "camera_aware_cross_modal_v2"
            )
            for saved_version in ("camera_aware_cross_modal_v1", None):
                metadata = dict(job.checkpoint_metadata)
                if saved_version is None:
                    metadata.pop("tfc_version")
                else:
                    metadata["tfc_version"] = saved_version
                with self.assertRaisesRegex(ValueError, "tfc_version"):
                    _validate_checkpoint_metadata(
                        job.checkpoint_metadata, {"checkpoint_metadata": metadata}
                    )
            for saved in ("post_neck", None):
                metadata = dict(job.checkpoint_metadata)
                if saved is None:
                    metadata.pop("tfc_cross_modal_space")
                else:
                    metadata["tfc_cross_modal_space"] = saved
                with self.assertRaisesRegex(ValueError, "tfc_cross_modal_space"):
                    _validate_checkpoint_metadata(
                        job.checkpoint_metadata, {"checkpoint_metadata": metadata}
                    )


if __name__ == "__main__":
    unittest.main()
