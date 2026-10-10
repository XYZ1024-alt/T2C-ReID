"""Run a fixed-endpoint PRCC TFC rescue experiment on the AutoDL host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant",
        choices=("weak", "no-cross-modal", "pre-neck", "no-tfc", "consistent"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout-seed", type=int, default=0)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--after", type=Path)
    args = parser.parse_args()
    root = args.artifacts.resolve()
    if args.seed < 0 or args.holdout_seed < 0:
        raise ValueError("Training and holdout seeds must be non-negative")
    name = f"prcc-448-e10-tfc-{args.variant}-s{args.seed}-h{args.holdout_seed}"
    for folder in ("status", "configs", "logs", "checkpoints"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    status = root / "status" / name
    with status.with_suffix(".pid").open("x") as stream:
        stream.write(f"{os.getpid()}\n")
    try:
        if args.after:
            print(f"Waiting for successful predecessor: {args.after}", flush=True)
            while not args.after.exists():
                time.sleep(30)
            if args.after.read_text().strip() != "0":
                raise RuntimeError(f"Predecessor failed: {args.after}")
        source = args.source.resolve()
        working = args.checkpoint_root.resolve() / name
        archive = root / "checkpoints" / name
        archive_in_place = working == archive
        args.checkpoint_root.mkdir(parents=True, exist_ok=True)
        # In-place retention needs Stage-1 + last + temporary best (~22.3 GiB).
        # No second checkpoint copy is made on the same capacity-limited disk.
        required_gib = 24 if archive_in_place else 27
        if shutil.disk_usage(args.checkpoint_root).free < required_gib * 1024**3:
            raise RuntimeError(f"Working disk needs at least {required_gib} GiB free")
        if not archive_in_place and shutil.disk_usage(root).free < 15 * 1024**3:
            raise RuntimeError("Archive disk needs at least 15 GiB free")
        if archive.exists():
            raise FileExistsError(archive)
        working.mkdir(exist_ok=False)
        overrides = [
            f"seed={args.seed}",
            "resume=null",
            "stage1_epochs=60",
            "epochs=10",
            "image_height=448",
            "image_width=224",
            "triplet_metric=cosine",
            "image_encoder_lr=0.000002",
            "image_encoder_layer_decay=0.9",
            "model_ema_decay=0.997",
            "validation_interval=1",
            "validation_holdout_ids=20",
            f"validation_holdout_seed={args.holdout_seed}",
            f"run_name={name}",
            f"checkpoint_dir={working}",
            f"hydra.run.dir={root / 'hydra' / name}",
        ]
        if args.variant in ("weak", "consistent"):
            overrides += ["tfc_weight=0.2"]
        elif args.variant == "no-cross-modal":
            # Preserve all surviving effective coefficients, including transfer KL.
            overrides += [
                f"tfc_weight={2.1 / 2.6}",
                "tfc_cross_modal_weight=0.0",
                f"tfc_transfer_reg_weight={0.01 * 2.6 / 2.1}",
            ]
        elif args.variant == "pre-neck":
            overrides += ["tfc_cross_modal_space=pre_neck"]
        else:
            overrides += ["tfc_weight=0.0"]
        env = os.environ | {
            "PYTHONPATH": str(source),
            "HF_HUB_OFFLINE": "1",
            "TQDM_DISABLE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        command = [
            "uv",
            "run",
            "--project",
            "/root/autodl-tmp/T2C-ReID",
            "--frozen",
            "--no-sync",
            "python",
            str(source / "scripts/train.py"),
        ]
        if args.variant == "consistent":
            subprocess.run(
                command[:7]
                + [
                    "-c",
                    (
                        "from t2c_reid.tfc import TFC_VERSION\n"
                        "if TFC_VERSION != 'camera_aware_cross_modal_v2':\n"
                        "    raise ValueError(f'Expected corrected TFC, got {TFC_VERSION}')\n"
                    ),
                ],
                cwd=source,
                env=env,
                check=True,
            )
        with (root / "configs" / f"{name}.yaml").open("x") as stream:
            subprocess.run(
                command + ["--cfg", "job"] + overrides,
                cwd=source,
                env=env,
                stdout=stream,
                check=True,
            )
        (root / "configs" / f"{name}.command.json").write_text(
            json.dumps(
                {
                    "command": command + overrides,
                    "source": str(source),
                    "started_at": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
            + "\n"
        )
        print(json.dumps(command + overrides), flush=True)
        result = subprocess.run(command + overrides, cwd=source, env=env, check=False)
        status.with_suffix(".train.exit").write_text(f"{result.returncode}\n")
        if result.returncode:
            raise RuntimeError(f"Training failed with exit {result.returncode}")
        if not archive_in_place:
            archive.mkdir(exist_ok=False)
        manifest = {}
        for filename in ("stage1_last.pth", "last.pth"):
            original, target = working / filename, archive / filename
            with original.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if not archive_in_place:
                shutil.copy2(original, target)
                with target.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise RuntimeError(f"Archive hash mismatch: {target}")
            manifest[filename] = {"sha256": digest, "bytes": target.stat().st_size}
            print(f"Archived and verified: {filename}", flush=True)
        (root / "configs" / f"{name}.archive.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        # Predeclared final-epoch protocol: process-best is a temporary working file.
        # Delete only files created by this runner, after both retained files verify.
        disposable = (
            ("best.pth",)
            if archive_in_place
            else ("stage1_last.pth", "last.pth", "best.pth")
        )
        for filename in disposable:
            (working / filename).unlink(missing_ok=True)
        (working / "archive-location.json").write_text(
            json.dumps({"archive": str(archive), "retention": "stage1-and-final"})
            + "\n"
        )
    except BaseException:
        status.with_suffix(".exit").write_text("1\n")
        raise
    else:
        status.with_suffix(".exit").write_text("0\n")
        print(f"Completed: {name}", flush=True)


if __name__ == "__main__":
    main()
