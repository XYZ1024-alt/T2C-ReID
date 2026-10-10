"""Compare final checkpoints from a matched TFC holdout ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--expected-epoch", required=True, type=int)
    parser.add_argument(
        "--variant",
        choices=(
            "no-tfc",
            "weak",
            "no-cross-modal",
            "pre-neck",
            "weak-vs-no-tfc",
            "consistent-vs-weak",
            "consistent-vs-no-tfc",
        ),
        default="no-tfc",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    records = []
    for path in (args.baseline, args.candidate):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (
            checkpoint["stage"] != "stage2"
            or checkpoint["epoch"] != args.expected_epoch
        ):
            raise ValueError(
                f"Expected a final Stage-2 epoch {args.expected_epoch}: {path}"
            )
        metadata = checkpoint["checkpoint_metadata"]
        if metadata["schema_version"] != 3 or metadata["dataset"] != "prcc":
            raise ValueError(f"Expected a schema-3 PRCC checkpoint: {path}")
        if metadata.get("validation_holdout_ids", 0) <= 0:
            raise ValueError(
                f"This comparison must use training-identity holdout: {path}"
            )
        if metadata.get("model_ema_decay", 0.0) <= 0.0:
            raise ValueError(f"This comparison requires an EMA checkpoint: {path}")
        records.append(
            {
                "checkpoint": str(path),
                "epoch": checkpoint["epoch"],
                "metadata": metadata,
                "metrics": checkpoint["metrics"],
            }
        )
        del checkpoint
    baseline, candidate = records
    differences = {
        key: [baseline["metadata"].get(key), candidate["metadata"].get(key)]
        for key in baseline["metadata"].keys() | candidate["metadata"].keys()
        if baseline["metadata"].get(key) != candidate["metadata"].get(key)
    }
    expected_differences = {
        "no-tfc": {"tfc_weight": [1.0, 0.0]},
        "weak": {"tfc_weight": [1.0, 0.2]},
        "weak-vs-no-tfc": {"tfc_weight": [0.0, 0.2]},
        "consistent-vs-weak": {
            "tfc_version": [
                "camera_aware_cross_modal_v1",
                "camera_aware_cross_modal_v2",
            ],
        },
        "consistent-vs-no-tfc": {
            "tfc_version": [
                "camera_aware_cross_modal_v1",
                "camera_aware_cross_modal_v2",
            ],
            "tfc_weight": [0.0, 0.2],
        },
        "no-cross-modal": {
            "tfc_weight": [1.0, 2.1 / 2.6],
            "tfc_cross_modal_weight": [0.5, 0.0],
            "tfc_transfer_reg_weight": [0.01, 0.01 * 2.6 / 2.1],
        },
        # The original control snapshot predates the configurable space and has
        # fixed post-neck behavior. This compares results, not resume compatibility.
        "pre-neck": {"tfc_cross_modal_space": [None, "pre_neck"]},
    }[args.variant]
    if differences != expected_differences:
        raise ValueError(
            f"Unexpected metadata differences for {args.variant}: {differences}"
        )
    result = {
        "variant": args.variant,
        "baseline": baseline,
        "candidate": candidate,
        "metadata_differences": differences,
        "delta_mAP": candidate["metrics"]["mAP"] - baseline["metrics"]["mAP"],
        "delta_raw_mAP": candidate["metrics"]["extras"]["raw_mAP"]
        - baseline["metrics"]["extras"]["raw_mAP"],
        "note": "Final-epoch original EMA comparison; no BN recalibration, test tuning, or peak selection.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"baseline_mAP={baseline['metrics']['mAP']:.10f} candidate_mAP={candidate['metrics']['mAP']:.10f} delta_percentage_points={100 * result['delta_mAP']:.6f}"
    )
    print(f"Only checkpoint metadata difference: {differences}")


if __name__ == "__main__":
    main()
