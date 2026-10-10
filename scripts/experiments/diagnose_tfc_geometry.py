"""Inspect training-only TFC prototype geometry without loading the backbone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import normalize


def distribution(values: torch.Tensor) -> dict[str, float] | None:
    values = values.float().flatten()
    if values.numel() == 0:
        return None
    return {
        "mean": values.mean().item(),
        "p05": values.quantile(0.05).item(),
        "median": values.median().item(),
        "p95": values.quantile(0.95).item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    metadata = checkpoint["checkpoint_metadata"]
    if (
        checkpoint["stage"] != "stage2"
        or metadata.get("validation_holdout_ids", 0) <= 0
    ):
        raise ValueError("Expected a Stage-2 holdout checkpoint")
    tensor_names = (
        "visual_local_centers",
        "text_local_centers",
        "visual_local_initialized",
        "text_local_initialized",
        "camera_transfer_logits",
        "camera_prior",
        "class_weights",
        "identity_momenta",
        "train_camera_active",
        "identity_camera_counts",
    )
    state = {
        name: checkpoint["model_state"][f"tfc_bank.{name}"].float().clone()
        for name in tensor_names
    }
    visual = normalize(state["visual_local_centers"], dim=-1)
    text = normalize(state["text_local_centers"], dim=-1)
    initialized = (
        state["visual_local_initialized"].bool()
        & state["text_local_initialized"].bool()
    )
    identities, cameras, _ = visual.shape
    active_cameras = torch.nonzero(state["train_camera_active"].bool()).flatten()
    results = []
    for camera in active_cameras.tolist():
        present = initialized[:, camera]
        v, t = visual[present, camera], text[present, camera]
        count = int(present.sum())
        if count < 2:
            raise ValueError(
                f"Camera {camera} needs at least two initialized identities"
            )
        different = ~torch.eye(count, dtype=torch.bool)
        row = {"camera_index": camera, "initialized_identities": count}
        for name, centers in (("visual", v), ("text", t)):
            row[name] = {
                "mean_direction_norm": centers.mean(dim=0).norm().item(),
                "between_identity_cosine": distribution(
                    (centers @ centers.T)[different]
                ),
            }
        for name, targets in (
            ("text", t),
            ("mean_removed_text", normalize(t - t.mean(dim=0), dim=-1)),
        ):
            scores = v @ targets.T
            row[f"visual_to_{name}"] = {
                "matched_cosine": distribution(scores.diag()),
                "mismatched_cosine": distribution(scores[different]),
                "training_prototype_top1": (scores.argmax(dim=1) == torch.arange(count))
                .float()
                .mean()
                .item(),
            }
        results.append(row)
    cross_camera = []
    for source in range(cameras):
        for target in range(source + 1, cameras):
            shared = initialized[:, source] & initialized[:, target]
            cross_camera.append(
                {
                    "cameras": [source, target],
                    "shared_initialized_identities": int(shared.sum()),
                    "visual_same_identity_cosine": distribution(
                        (visual[shared, source] * visual[shared, target]).sum(dim=-1)
                    ),
                    "text_same_identity_cosine": distribution(
                        (text[shared, source] * text[shared, target]).sum(dim=-1)
                    ),
                }
            )
    logits = state["camera_transfer_logits"][active_cameras][:, active_cameras]
    logits.fill_diagonal_(-torch.inf)
    result = {
        "checkpoint": str(args.checkpoint),
        "epoch": checkpoint["epoch"],
        "metadata": metadata,
        "identities": identities,
        "cameras": cameras,
        "active_camera_indices": active_cameras.tolist(),
        "initialized_pair_count": int(initialized.sum()),
        "absent_training_pairs": torch.nonzero(
            state["identity_camera_counts"] == 0
        ).tolist(),
        "observed_but_uninitialized_pairs": torch.nonzero(
            (state["identity_camera_counts"] > 0) & ~initialized
        ).tolist(),
        "initialized_without_training_samples": torch.nonzero(
            (state["identity_camera_counts"] == 0) & initialized
        ).tolist(),
        "per_camera": results,
        "cross_camera": cross_camera,
        "transfer_probabilities": logits.softmax(dim=1).tolist(),
        "camera_prior": state["camera_prior"].tolist(),
        "class_weights": distribution(state["class_weights"]),
        "identity_momenta": distribution(state["identity_momenta"]),
        "scope": "Training EMA prototypes from raw checkpoint; not held-out retrieval metrics. Mean-removal is a geometry diagnostic, not a validated model change.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
