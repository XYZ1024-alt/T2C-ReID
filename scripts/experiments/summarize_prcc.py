"""Summarize validated PRCC epochs from the training CLI's existing text logs."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    stage2_epoch: int
    map: float
    raw_map: float | None
    image_only_map: float | None
    rank1: float
    triplet_active_fraction: float


def read_epochs(path: Path, stage1_epochs: int) -> list[EpochMetrics]:
    epochs: list[EpochMetrics] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.startswith("epoch=") or " mAP=" not in line:
            continue
        fields = dict(token.split("=", 1) for token in line.split())
        try:
            epoch = int(fields["epoch"])
            values = {
                key: float(fields[key])
                for key in (
                    "mAP",
                    "rank1",
                    "triplet_active_fraction",
                    "raw_mAP",
                    "image_only_mAP",
                )
                if key in fields
            }
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError("non-finite validation metrics")
            if epoch <= stage1_epochs or not 0.0 <= values["mAP"] <= 1.0:
                raise ValueError("invalid Stage-2 epoch or mAP")
            epochs.append(
                EpochMetrics(
                    epoch=epoch,
                    stage2_epoch=epoch - stage1_epochs,
                    map=values["mAP"],
                    raw_map=values.get("raw_mAP"),
                    image_only_map=values.get("image_only_mAP"),
                    rank1=values["rank1"],
                    triplet_active_fraction=values["triplet_active_fraction"],
                )
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Cannot parse {path}:{line_number}: {exc}") from exc
    return epochs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--stage1-epochs", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for path in args.logs:
        epochs = read_epochs(path, args.stage1_epochs)
        best = max(epochs, key=lambda row: row.map) if epochs else None
        last = epochs[-1] if epochs else None
        runs.append(
            {
                "log": str(path),
                "best": asdict(best) if best is not None else None,
                "last": asdict(last) if last is not None else None,
                "epochs": [asdict(row) for row in epochs],
            }
        )
        if best is None or last is None:
            print(f"{path.name}: no completed validation yet")
        else:
            print(
                f"{path.name}: last e{last.stage2_epoch} mAP={last.map:.4f} "
                f"raw={last.raw_map}; best e{best.stage2_epoch} mAP={best.map:.4f}"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "precision_note": "Text logs round metrics to four decimal places.",
                "runs": runs,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
