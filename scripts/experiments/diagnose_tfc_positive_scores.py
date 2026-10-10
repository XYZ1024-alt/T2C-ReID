"""Check positive-score gradients using saved training prototypes as queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from t2c_reid.tfc import TFC_VERSION, CameraAwareTFCBank


def probe(
    bank: CameraAwareTFCBank,
    beta: float,
    temperature: float,
    queries: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, object]:
    initialized = bank.visual_local_initialized & bank.text_local_initialized
    pairs = initialized.nonzero()
    prototype_ids, prototype_cameras = pairs.T
    prototypes = normalize(
        bank.visual_local_centers[initialized]
        + beta * bank.text_local_centers[initialized],
        dim=-1,
    ).detach()
    features, ids, cameras = (
        (prototypes, prototype_ids, prototype_cameras) if queries is None else queries
    )
    query = features.detach().float().clone().requires_grad_(True)
    same_id = ids[:, None] == prototype_ids[None, :]
    positive = same_id & (cameras[:, None] != prototype_cameras[None, :])
    negative = ~same_id
    if not positive.any(dim=1).all() or not negative.any(dim=1).all():
        raise ValueError("Every query must have positives and negatives")
    scores = query @ prototypes.T / temperature
    log_weights = bank.camera_transfer_log_probabilities()[cameras][
        :, prototype_cameras
    ]
    log_weights = log_weights - torch.logsumexp(
        log_weights.masked_fill(~positive, -torch.inf), dim=1, keepdim=True
    )
    numerator = (scores + log_weights).masked_fill(~positive, -torch.inf)
    negative_scores = scores.masked_fill(~negative, -torch.inf)
    weights = bank.class_weights[ids]
    log_ratio = negative_scores.logsumexp(dim=1) - numerator.logsumexp(dim=1)
    row_losses = torch.logaddexp(torch.zeros_like(log_ratio), log_ratio)
    reconstructed = (row_losses * weights).sum() / weights.sum()
    actual, coverage = bank._cross_camera_loss(
        query, ids, cameras, weights, beta, temperature
    )
    torch.testing.assert_close(actual, reconstructed, atol=1e-6, rtol=1e-6)
    actual_query_gradient = torch.autograd.grad(actual, query, retain_graph=True)[0]
    reference_query_gradient = torch.autograd.grad(
        reconstructed, query, retain_graph=True
    )[0]
    torch.testing.assert_close(
        actual_query_gradient, reference_query_gradient, atol=1e-6, rtol=1e-5
    )
    gradient = torch.autograd.grad(reconstructed, scores)[0]
    expected = (negative_scores.softmax(dim=1) - numerator.softmax(dim=1)) * (
        log_ratio.sigmoid() * weights / weights.sum()
    )[:, None]
    torch.testing.assert_close(gradient, expected, atol=1e-7, rtol=1e-5)
    # Undo sample weighting to report per-query d(loss)/d(temperature-scaled score).
    row_gradient = gradient.detach() / (weights / weights.sum())[:, None]
    rows = []
    for source in cameras.unique().tolist():
        for target in prototype_cameras.unique().tolist():
            if source == target:
                continue
            mask = (
                positive
                & (cameras[:, None] == source)
                & (prototype_cameras[None, :] == target)
            )
            values = row_gradient[mask]
            if values.numel() == 0:
                continue
            rows.append(
                {
                    "source_camera_index": source,
                    "target_camera_index": target,
                    "positive_pairs": values.numel(),
                    "positive_derivative_count": int((values > 1e-6).sum()),
                    "positive_derivative_fraction": float(
                        (values > 1e-6).float().mean()
                    ),
                    "mean_score_derivative": float(values.mean()),
                    "max_score_derivative": float(values.max()),
                }
            )
    return {
        "loss": float(actual.detach()),
        "coverage": float(coverage),
        "query_gradient_max_error": float(
            (actual_query_gradient - reference_query_gradient).abs().max()
        ),
        "per_camera_pair": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    metadata = checkpoint["checkpoint_metadata"]
    if metadata["tfc_version"] != TFC_VERSION:
        raise ValueError("Use the matching archived probe for an older TFC objective")
    if (
        checkpoint["stage"] != "stage2"
        or metadata.get("validation_holdout_ids", 0) <= 0
    ):
        raise ValueError("Requires a Stage-2 training-holdout checkpoint")
    state = {
        name.removeprefix("tfc_bank."): value
        for name, value in checkpoint["model_state"].items()
        if name.startswith("tfc_bank.")
    }
    bank = CameraAwareTFCBank(
        state["identity_counts"],
        state["identity_camera_counts"],
        feature_dim=state["visual_local_centers"].shape[-1],
        head_momentum=metadata["tfc_momentum"],
        tail_momentum=metadata["tfc_tail_momentum"],
        class_balance_beta=metadata["tfc_class_balance_beta"],
    )
    bank.load_state_dict(state, strict=True)
    results = {
        "learned_transfer": probe(
            bank, metadata["beta"], metadata["tfc_contrast_temperature"]
        )
    }
    with torch.no_grad():
        bank.camera_transfer_logits.zero_()
    results["uniform_transfer_counterfactual"] = probe(
        bank, metadata["beta"], metadata["tfc_contrast_temperature"]
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "epoch": checkpoint["epoch"],
        "results": results,
        "positive_derivative_threshold": 1e-6,
        "scope": "Saved fused training prototypes used as query surrogates, not actual image retrieval features. Positive score derivative means lowering that score alone lowers this objective; coupled feature updates need not lower it. No images, optimizer step, checkpoint write, or held-out evaluation.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
