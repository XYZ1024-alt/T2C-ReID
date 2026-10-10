"""Measure loss-gradient conflicts at pre-neck visual features on training PK batches."""

from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from dataclasses import replace
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import torch
from diagnose_tfc_positive_scores import probe as probe_positive_scores

from scripts.train import (
    TwoStageTrainingJob,
    _restore_job_state,
    _validate_checkpoint_metadata,
)
from t2c_reid.anchors import IdentityAnchorProvider
from t2c_reid.configuration import compose_training_config
from t2c_reid.jobs.siglip2_reid import (
    JobDataConfig,
    _job_config_from_training_config,
    _stage2_loss_config,
    _train_loader,
    _training_batch,
    build_training_job,
    load_dataset_bundle,
    load_transformers_siglip2,
)
from t2c_reid.training import Stage2LossInputs, stage2_loss_breakdown
from t2c_reid.transforms import Siglip2ImageTransform


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--probe-positive-scores", action="store_true")
    parser.add_argument(
        "--probe-cross-modal-space",
        choices=("post_neck", "pre_neck"),
        help="Counterfactual loss-space probe after strict checkpoint loading; no training",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    if args.batches < 1:
        raise ValueError("batches must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    config = compose_training_config(args.overrides)
    if config.dataset != "prcc" or config.validation_holdout_ids <= 0:
        raise ValueError("Requires PRCC training-identity holdout")
    random.seed(0)
    torch.manual_seed(0)
    loaded = load_transformers_siglip2(config.siglip2_model_name)
    built = build_training_job(config, siglip2_loader=lambda _: loaded)
    job = built.stage2 if isinstance(built, TwoStageTrainingJob) else built
    job = replace(job, optimizer=None)
    checkpoint = torch.load(
        args.checkpoint, weights_only=True, mmap=True, map_location="cpu"
    )
    if checkpoint["stage"] == "stage2":
        _restore_job_state(job, checkpoint)
    elif (
        checkpoint["stage"] == "stage1" and checkpoint["epoch"] == config.stage1_epochs
    ):
        # This is a model-only initialization diagnostic, never a training resume.
        # Stage-1 has no Stage-2 optimizer/EMA state to restore.
        _validate_checkpoint_metadata(job.checkpoint_metadata, checkpoint)
        job.model.load_state_dict(checkpoint["model_state"])
    else:
        raise ValueError("Expected Stage-2 or completed Stage-1 checkpoint")
    job.model.requires_grad_(False)
    job.model.train()
    model = job.model.retrieval_model
    bank = job.model.tfc_bank
    job_config = _job_config_from_training_config(config)
    loss_config = _stage2_loss_config(job_config, loaded.model)
    if args.probe_cross_modal_space is not None:
        # Keep checkpoint validation and model state intact. Only this diagnostic's
        # loss input path changes, so this must never be treated as a resumed run.
        loss_config = replace(
            loss_config, tfc_cross_modal_space=args.probe_cross_modal_space
        )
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
    precision = job.auxiliary_state.precision
    with precision.autocast():
        anchors = IdentityAnchorProvider(
            model, data.num_train_ids, frozen=True
        ).anchors()
    inputs = Stage2LossInputs(job.model.classifier, bank, anchors, loss_config)
    captured: list[torch.Tensor] = []
    captured_retrieval: list[torch.Tensor] = []
    original_forward = model.forward_stage2

    def capture_stage2(
        images: torch.Tensor, camera_ids: torch.Tensor, person_ids: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        outputs = original_forward(images, camera_ids, person_ids)
        captured_retrieval.append(outputs["retrieval"].detach())
        return outputs

    def capture_visual(
        module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        leaf = output.detach().requires_grad_(True)
        captured.append(leaf)
        return leaf

    handle = model.image_encoder.register_forward_hook(capture_visual)
    rows = []
    try:
        for index, batch in enumerate(
            islice(_train_loader(data.train, job_config), args.batches)
        ):
            captured.clear()
            captured_retrieval.clear()
            bank.begin_update_window()
            try:
                training_batch = _training_batch(batch, job_config.device)
                capture_context = (
                    patch.object(model, "forward_stage2", side_effect=capture_stage2)
                    if args.probe_positive_scores
                    else nullcontext()
                )
                with precision.autocast(), capture_context:
                    losses = stage2_loss_breakdown(model, training_batch, inputs)
                if len(captured) != 1:
                    raise RuntimeError("Expected exactly one captured visual forward")
                visual = captured[0]
                weights = loss_config.tfc_loss_config()
                scale = loss_config.tfc_weight / weights.main_weight_sum
                terms = {
                    "reid_triplet": losses.identity + losses.triplet,
                    "alignment": loss_config.alignment_weight * losses.alignment,
                    "tfc_local": scale * weights.local_weight * losses.tfc_local,
                    "tfc_global": scale * weights.global_weight * losses.tfc_global,
                    "tfc_cross_modal": scale
                    * weights.cross_modal_weight
                    * losses.tfc_cross_modal,
                    "tfc_cross_camera": scale
                    * weights.cross_camera_weight
                    * losses.tfc_cross_camera,
                    "tfc_total": loss_config.tfc_weight * losses.tfc,
                }
                gradients = {
                    name: torch.autograd.grad(term, visual, retain_graph=True)[0]
                    .float()
                    .flatten()
                    for name, term in terms.items()
                }
                reference = gradients["reid_triplet"]
                row = {"batch": index, "terms": {}, "per_camera": {}}
                for name, gradient in gradients.items():
                    row["terms"][name] = {
                        "weighted_loss": terms[name].detach().float().item(),
                        **_gradient_statistics(gradient, reference),
                    }
                for camera in training_batch.camera_ids.unique().tolist():
                    mask = training_batch.camera_ids == camera
                    camera_reference = reference.reshape_as(visual)[mask]
                    row["per_camera"][camera] = {
                        "samples": int(mask.sum()),
                        "terms": {
                            name: _gradient_statistics(
                                gradient.reshape_as(visual)[mask], camera_reference
                            )
                            for name, gradient in gradients.items()
                        },
                    }
                if args.probe_positive_scores:
                    if len(captured_retrieval) != 1:
                        raise RuntimeError("Expected one captured retrieval batch")
                    queries = (
                        torch.nn.functional.normalize(
                            captured_retrieval[0].float(), dim=-1
                        ),
                        training_batch.person_ids,
                        training_batch.camera_ids,
                    )
                    score_probe = probe_positive_scores(
                        bank, model.beta, weights.contrast_temperature, queries
                    )
                    if abs(score_probe["loss"] - losses.tfc_cross_camera.item()) > 1e-6:
                        raise ValueError(
                            "Positive-score probe differs from actual batch loss"
                        )
                    row["positive_score_probe"] = score_probe
                rows.append(row)
                print(json.dumps(row), flush=True)
            finally:
                bank.rollback_update_window()
    finally:
        handle.remove()
    result = {
        "checkpoint": str(args.checkpoint),
        "epoch": checkpoint["epoch"],
        "stage": checkpoint["stage"],
        "overrides": args.overrides,
        "training_ids": data.num_train_ids,
        "diagnostic_seed": 0,
        "counterfactual_cross_modal_space": args.probe_cross_modal_space,
        "camera_raw_ids": data.camera_raw_ids,
        "batches": rows,
        "scope": "Raw checkpoint, train transforms and BN batch statistics; gradients at pre-neck features, not backbone-parameter gradients. No optimizer step or checkpoint write.",
        "prototype_probe": "Each batch starts from checkpoint prototypes and rolls back updates; Stage-1 probes therefore each start from cold prototypes.",
        "camera_scope": "Partitions feature-gradient rows by camera; not gradients of separate camera-only losses, since BN and pairwise terms couple batch rows.",
        "positive_score_scope": "When enabled, captures actual forward_stage2 retrieval features and checks score derivatives against the same batch loss. Does not alter model output or use prototype queries.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


def _gradient_statistics(
    gradient: torch.Tensor, reference: torch.Tensor
) -> dict[str, float | None]:
    gradient, reference = gradient.flatten(), reference.flatten()
    norm = gradient.norm()
    denominator = norm * reference.norm()
    return {
        "gradient_norm": norm.item(),
        "cosine_to_reid_triplet": (
            (gradient @ reference / denominator).item()
            if denominator.item() > 0
            else None
        ),
    }


if __name__ == "__main__":
    main()
