"""Plot completed TFC holdout curves with exact final-checkpoint endpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from summarize_prcc import read_epochs


def final_maps(path: Path) -> tuple[float, float]:
    comparison = json.loads(path.read_text())
    values = []
    for role in ("baseline", "candidate"):
        record = comparison[role]
        metadata = record["metadata"]
        if (
            record["epoch"] != 70
            or metadata["validation_holdout_ids"] != 20
            or metadata["validation_holdout_seed"] != 0
            or metadata["dataset"] != "prcc"
            or metadata["model_ema_decay"] != 0.997
        ):
            raise ValueError(f"Expected fixed final PRCC holdout endpoint: {path}")
        values.append(float(record["metrics"]["mAP"]))
    return values[0], values[1]


def curve(path: Path, exact_final_map: float) -> list[float]:
    rows = read_epochs(path, stage1_epochs=60)
    if [row.stage2_epoch for row in rows] != list(range(1, 11)):
        raise ValueError(f"Expected exactly ten completed Stage-2 epochs: {path}")
    result = [row.map for row in rows]
    if abs(result[-1] - exact_final_map) > 0.000051:
        raise ValueError(f"Log and exact final metric disagree: {path}")
    result[-1] = exact_final_map
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--rescue-root", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Output filename stem"
    )
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old, rescue = args.baseline_root, args.rescue_root
    baseline_curves = {}
    for seed in (0, 1):
        full, disabled = final_maps(old / f"tfc-pair-s{seed}-final.json")
        baseline_curves[seed] = {
            "full": curve(old / "logs" / f"448-e10-s{seed}.log", full),
            "disabled": curve(old / "logs" / f"448-e10-notfc-s{seed}.log", disabled),
        }
    candidates = {"Original TFC": baseline_curves[0]["full"]}
    variants = [("pre-neck", "Pre-neck alignment"), ("weak", "TFC weight 0.2")]
    if (rescue / "no-cross-modal-final-comparison.json").exists():
        variants.append(("no-cross-modal", "No direct cross-modal term"))
    for variant, label in variants:
        status = rescue / "status" / f"prcc-448-e10-tfc-{variant}-s0.verify.exit"
        if status.read_text().strip() != "0":
            raise ValueError(f"Independent verification has not passed: {variant}")
        full, final = final_maps(rescue / f"{variant}-final-comparison.json")
        if full != baseline_curves[0]["full"][-1]:
            raise ValueError(f"Baseline mismatch: {variant}")
        candidates[label] = curve(rescue / f"{variant}.log", final)
    epochs = list(range(1, 11))
    deltas = {
        label: [
            100 * (value - reference)
            for value, reference in zip(
                values, baseline_curves[0]["disabled"], strict=True
            )
        ]
        for label, values in candidates.items()
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    colors = ["#a33c34", "#315b8a", "#267653", "#875495"]
    for (label, values), color in zip(deltas.items(), colors, strict=False):
        axes[0].plot(
            epochs,
            values,
            marker="o",
            markersize=3.8,
            linewidth=1.8,
            label=label,
            color=color,
        )
    for seed, color in ((0, "#a33c34"), (1, "#b57827")):
        values = baseline_curves[seed]
        delta = [
            100 * (a - b)
            for a, b in zip(values["full"], values["disabled"], strict=True)
        ]
        axes[1].plot(
            epochs,
            delta,
            marker="o",
            markersize=3.8,
            linewidth=1.8,
            label=f"Training seed {seed}",
            color=color,
        )
    axes[0].set_title("Completed rescue comparisons | seed 0")
    axes[1].set_title("Original TFC vs no TFC | two seeds")
    axes[0].set_ylabel("EMA mAP difference vs no TFC (percentage points)")
    for axis in axes:
        axis.axhline(
            0, color="#555555", linewidth=1, linestyle="--", label="No TFC reference"
        )
        axis.set_xlabel("Stage-2 epoch (fixed endpoint: 10)")
        axis.set_xticks(epochs)
        axis.grid(axis="y", alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("PRCC training-ID holdout: training dynamics", fontsize=13)
    fig.text(
        0.5,
        0.015,
        "20 held-out training IDs; holdout seed 0. Epochs 1–9: rounded logs; epoch 10: exact checkpoints. No test results.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(args.output.with_suffix(f".{extension}"), dpi=180)
    plt.close(fig)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "seed0_deltas_pp": deltas,
                "baseline_curves": baseline_curves,
                "matplotlib_version": matplotlib.__version__,
                "scope": "Completed original-EMA holdout curves; not peak selection, confidence intervals, or test results.",
            },
            indent=2,
        )
        + "\n"
    )
    print(args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
