"""Compare EMA BNNeck buffers with statistics recalibrated on training IDs only.

This diagnostic leaves the checkpoint unchanged. It uses the project's frozen
feature cache and PK sampler, then PyTorch's update_bn on the feature head.
Use --original-only to verify final-epoch metrics without recalibration.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path

import torch
from torch.optim.swa_utils import update_bn

from scripts.train import TwoStageTrainingJob, _restore_job_state
from t2c_reid.configuration import compose_training_config
from t2c_reid.jobs.siglip2_reid import (
    BNNeck,
    JobDataConfig,
    Siglip2ReIDTrainingModel,
    Stage1FeatureCache,
    Stage2AuxiliaryState,
    _job_config_from_training_config,
    build_training_job,
    load_dataset_bundle,
    load_transformers_siglip2,
)
from t2c_reid.transforms import Siglip2ImageTransform


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration-seed", type=int, default=0)
    parser.add_argument(
        "--original-only",
        action="store_true",
        help="Reproduce final-epoch holdout metrics without BN recalibration",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Diagnostic output already exists: {args.output}")
    config = compose_training_config(args.overrides)
    if config.dataset != "prcc" or config.validation_holdout_ids <= 0:
        raise ValueError("This diagnostic requires PRCC training-identity holdout")
    if config.model_ema_decay <= 0 or config.reid_head != "bnneck":
        raise ValueError("This diagnostic requires EMA and BNNeck")
    if config.report_rerank or config.flip_tta:
        raise ValueError("This diagnostic uses primary retrieval without rerank/TTA")

    random.seed(args.calibration_seed)
    torch.manual_seed(args.calibration_seed)
    loaded = load_transformers_siglip2(config.siglip2_model_name)
    built = build_training_job(config, siglip2_loader=lambda _: loaded)
    job = built.stage2 if isinstance(built, TwoStageTrainingJob) else built
    # Inference needs model and EMA state; it does not need Adam moments on GPU.
    job = replace(job, optimizer=None)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    if checkpoint["stage"] != "stage2":
        raise ValueError("Expected a Stage-2 checkpoint")
    _restore_job_state(job, checkpoint)
    if not isinstance(job.model, Siglip2ReIDTrainingModel):
        raise TypeError("Expected the SigLIP 2 ReID training model")
    if not isinstance(job.auxiliary_state, Stage2AuxiliaryState):
        raise TypeError("Expected Stage-2 auxiliary state")
    ema = job.auxiliary_state.model_ema
    if ema is None:
        raise ValueError("Checkpoint has no model EMA")
    head = job.model.retrieval_model.feature_head
    if not isinstance(head, BNNeck):
        raise TypeError("Expected BNNeck feature head")
    epoch = int(checkpoint["epoch"])
    if args.original_only and epoch != config.stage1_epochs + config.epochs:
        raise ValueError(
            "Original-only verification requires the configured final epoch"
        )
    print(f"Validating original EMA at epoch {epoch}", flush=True)
    before = job.validate(epoch)
    print(f"Original EMA mAP={before.map:.8f}", flush=True)

    if args.original_only:
        differences = {
            "mAP": before.map - checkpoint["metrics"]["mAP"],
            "raw_mAP": before.extras["raw_mAP"]
            - checkpoint["metrics"]["extras"]["raw_mAP"],
        }
        result = {
            "checkpoint": str(args.checkpoint),
            "epoch": epoch,
            "overrides": args.overrides,
            "method": "Independent original EMA/raw holdout retrieval; no BN recalibration",
            "metrics": {"mAP": before.map, "cmc": before.cmc, "extras": before.extras},
            "differences_from_checkpoint": differences,
            "matches_checkpoint": all(
                abs(value) <= 1e-6 for value in differences.values()
            ),
        }
        _write_result(args.output, result)
        if not result["matches_checkpoint"]:
            raise RuntimeError(f"Reproduced mAP differs from checkpoint: {differences}")
        return

    data = load_dataset_bundle(
        JobDataConfig(
            config.dataset,
            config.data_root,
            config.validation_holdout_ids,
            config.validation_holdout_seed,
        ),
        Siglip2ImageTransform(
            loaded.image_processor, image_size=(config.image_height, config.image_width)
        ),
        backend=config.data_backend,
    )
    cache = Stage1FeatureCache(
        data.train_eval, _job_config_from_training_config(config)
    )
    random.seed(args.calibration_seed)
    torch.manual_seed(args.calibration_seed)
    print(f"Calibrating from {data.num_train_ids} training identities", flush=True)
    raw_batch_count = head.bn.num_batches_tracked.clone()
    with torch.no_grad(), ema.applied():
        cache.ensure_extracted(job.model, job.auxiliary_state.precision)
        old_mean = head.bn.running_mean.clone()
        old_var = head.bn.running_var.clone()
        update_bn((batch.visual_raw.float() for batch in cache.batches()), head)
        shadow = ema.state_dict()["shadow"]
        for name in ("running_mean", "running_var"):
            shadow[f"feature_head.bn.{name}"].copy_(getattr(head.bn, name))
        mean_shift = (head.bn.running_mean - old_mean).norm().item()
        variance_ratio = (head.bn.running_var / old_var.clamp_min(1e-12)).mean().item()
    head.bn.num_batches_tracked.copy_(raw_batch_count)
    print("Validating recalibrated EMA", flush=True)
    after = job.validate(epoch)
    if abs(before.extras["raw_mAP"] - after.extras["raw_mAP"]) > 1e-6:
        raise RuntimeError("EMA-only calibration unexpectedly changed raw retrieval")
    result = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch,
        "checkpoint_mAP": checkpoint["metrics"]["mAP"],
        "overrides": args.overrides,
        "calibration_seed": args.calibration_seed,
        "calibration_train_ids": data.num_train_ids,
        "holdout_ids": config.validation_holdout_ids,
        "holdout_seed": config.validation_holdout_seed,
        "method": "EMA train-eval features, PK batches, torch.optim.swa_utils.update_bn",
        "before": {"mAP": before.map, "cmc": before.cmc, "extras": before.extras},
        "after": {"mAP": after.map, "cmc": after.cmc, "extras": after.extras},
        "delta_mAP": after.map - before.map,
        "running_mean_shift_l2": mean_shift,
        "running_variance_ratio_mean": variance_ratio,
    }
    _write_result(args.output, result)


def _write_result(output: Path, result: dict[str, object]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
