"""Verify a corrected-objective run against its two archived holdout controls."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from verify_tfc_runs import PREFIX


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--holdout-seed", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    root = args.artifacts.resolve()
    name = f"prcc-448-e10-tfc-consistent-s0-h{args.holdout_seed}"
    status = root / "status" / f"{name}.audit.exit"
    if status.exists():
        raise FileExistsError(status)
    try:
        record = json.loads((root / "configs" / f"{name}.command.json").read_text())
        source = Path(record["source"])
        scripts = root / "scripts"
        candidate = root / "checkpoints" / name
        if args.holdout_seed == 0:
            weak = Path(
                "/autodl-fs/data/t2c-tfc-restart-20261010/checkpoints/prcc-448-e10-tfc-weak-s0"
            )
            off = Path(
                "/autodl-fs/data/t2c-reid-20261009/checkpoints/prcc-cos-lr2e6-448-e10-notfc-s0-lld09-ema997-20261009"
            )
        else:
            controls = Path("/autodl-fs/data/t2c-tfc-followup-20261010/checkpoints")
            weak = controls / "prcc-448-e10-tfc-weak-s0-h1"
            off = controls / "prcc-448-e10-tfc-no-tfc-s0-h1"
        subprocess.run(
            PREFIX
            + [
                str(scripts / "compare_stage1_models.py"),
                "--baseline",
                str(weak / "stage1_last.pth"),
                "--candidate",
                str(candidate / "stage1_last.pth"),
                "--output",
                str(root / f"{name}.stage1-comparison.json"),
            ],
            check=True,
        )
        subprocess.run(
            PREFIX
            + [
                str(scripts / "verify_tfc_runs.py"),
                "--artifacts",
                str(root),
                name,
            ],
            check=True,
        )
        for label, baseline in (("weak", weak), ("no-tfc", off)):
            subprocess.run(
                PREFIX
                + [
                    str(scripts / "summarize_tfc_pair.py"),
                    "--baseline",
                    str(baseline / "last.pth"),
                    "--candidate",
                    str(candidate / "last.pth"),
                    "--variant",
                    f"consistent-vs-{label}",
                    "--expected-epoch",
                    "70",
                    "--output",
                    str(root / f"{name}.vs-{label}.json"),
                ],
                check=True,
            )
        probe_path = root / f"{name}.positive-image-scores.json"
        env = os.environ | {
            "PYTHONPATH": str(source),
            "HF_HUB_OFFLINE": "1",
            "TQDM_DISABLE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        subprocess.run(
            PREFIX
            + [
                str(scripts / "diagnose_tfc_gradients.py"),
                "--checkpoint",
                str(candidate / "last.pth"),
                "--output",
                str(probe_path),
                "--batches",
                "8",
                "--probe-positive-scores",
            ]
            + record["command"][8:],
            cwd=source,
            env=env,
            check=True,
        )
        probe = json.loads(probe_path.read_text())
        if len(probe["batches"]) != 8:
            raise ValueError("Expected eight training-image diagnostic batches")
        for batch in probe["batches"]:
            scores = batch["positive_score_probe"]
            if scores["query_gradient_max_error"] > 1e-6:
                raise ValueError("Reconstructed query gradients differ from production")
            if any(
                row["positive_derivative_count"] for row in scores["per_camera_pair"]
            ):
                raise ValueError(
                    "Corrected objective still has repelling positive score derivatives"
                )
    except Exception:
        status.write_text("1\n")
        raise
    status.write_text("0\n")
    print(f"Verified metrics, Stage-1 equality, metadata and score derivatives: {name}")


if __name__ == "__main__":
    main()
