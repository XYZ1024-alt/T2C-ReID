"""Independently reproduce each archived rescue run's fixed-endpoint mAP."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

PREFIX = [
    "uv",
    "run",
    "--project",
    "/root/autodl-tmp/T2C-ReID",
    "--frozen",
    "--no-sync",
    "python",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    (root / "verification").mkdir(exist_ok=True)
    for name in args.runs:
        if Path(name).name != name:
            raise ValueError("Run name must be a single path component")
        completion = root / "status" / f"{name}.exit"
        result_status = root / "status" / f"{name}.verify.exit"
        if result_status.exists():
            raise FileExistsError(result_status)
        print(f"Waiting for archive: {name}", flush=True)
        while not completion.exists():
            time.sleep(30)
        try:
            if completion.read_text().strip() != "0":
                raise RuntimeError(f"Training/archive failed: {name}")
            record = json.loads((root / "configs" / f"{name}.command.json").read_text())
            source = Path(record["source"])
            original = record["command"]
            if original[:7] != PREFIX or original[7] != str(
                source / "scripts/train.py"
            ):
                raise ValueError(f"Unexpected recorded training command: {name}")
            if "resume=null" not in original[8:]:
                raise ValueError(f"Expected fresh controlled training: {name}")
            command = (
                PREFIX
                + [
                    str(root / "scripts/diagnose_ema_bn.py"),
                    "--original-only",
                    "--checkpoint",
                    str(root / "checkpoints" / name / "last.pth"),
                    "--output",
                    str(root / "verification" / f"{name}.json"),
                ]
                + original[8:]
            )
            env = os.environ | {
                "PYTHONPATH": str(source),
                "HF_HUB_OFFLINE": "1",
                "TQDM_DISABLE": "1",
                "PYTHONUNBUFFERED": "1",
            }
            print(f"Verifying: {name}", flush=True)
            with (root / "verification" / f"{name}.log").open("x") as log:
                subprocess.run(
                    command,
                    cwd=source,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        except Exception:
            result_status.write_text("1\n")
            raise
        result_status.write_text("0\n")
        print(f"Verified: {name}", flush=True)


if __name__ == "__main__":
    main()
