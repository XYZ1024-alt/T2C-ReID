"""Compare a restarted rescue Stage-1 model with the full-TFC baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    baseline = torch.load(
        args.baseline, weights_only=True, mmap=True, map_location="cpu"
    )
    candidate = torch.load(
        args.candidate, weights_only=True, mmap=True, map_location="cpu"
    )
    for checkpoint in (baseline, candidate):
        if checkpoint["stage"] != "stage1" or checkpoint["epoch"] != 60:
            raise ValueError("Expected completed Stage-1 epoch 60")
    left, right = baseline["model_state"], candidate["model_state"]
    if left.keys() != right.keys():
        raise ValueError("Model state keys differ")
    differences = {}
    tensor_count = 0
    for name, value in left.items():
        other = right[name]
        if isinstance(value, torch.Tensor):
            tensor_count += 1
            if value.shape != other.shape or value.dtype != other.dtype:
                raise ValueError(f"Tensor contract differs: {name}")
            if not torch.equal(value, other):
                differences[name] = {
                    "different_elements": int(torch.count_nonzero(value != other)),
                    "max_absolute_difference": (value.float() - other.float())
                    .abs()
                    .max()
                    .item(),
                }
        elif value != other:
            differences[name] = {"baseline": value, "candidate": other}
    result = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "tensor_count": tensor_count,
        "model_state_exactly_equal": not differences,
        "differences": differences,
        "scope": "All model_state tensors and extra state; not optimizer or RNG equality",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if differences:
        raise ValueError("Stage-1 model states differ; inspect saved comparison")


if __name__ == "__main__":
    main()
