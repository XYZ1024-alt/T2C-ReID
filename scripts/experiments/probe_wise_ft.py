"""Offline read-only WiSE-FT vision-tower interpolation probe for Stage-2 checkpoints.

Linearly interpolates ONLY ``vision_model.*`` parameters between a fine-tuned
Stage-2 checkpoint (EMA weights by default) and the pretrained SigLIP 2
foundation model::

    theta(alpha) = (1 - alpha) * theta_ft + alpha * theta_0

while leaving ``BNNeck``, ``prompt_bank``, ``text_model``, and any extra
pooling parameters completely untouched. Evaluates cross-clothes and
same-clothes retrieval through the standard T2C-ReID evaluation pipeline and
never loads the PRCC test split when ``validation_holdout_ids > 0``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from t2c_reid.datasets import (
    ReIDMetadataDataset,
    RustReIDBatchCollator,
    collate_reid_batches,
    require_data_backend,
)
from t2c_reid.evaluation import evaluate_reid, require_evaluation_backend
from t2c_reid.jobs.siglip2_reid import (
    DEFAULT_RANKS,
    PROMPT_TEMPLATE_PREFIX,
    PROMPT_TEMPLATE_SUFFIX,
    BetaSchedule,
    JobDataConfig,
    Siglip2Loader,
    _build_feature_head,
    _encode_template_token_ids,
    _extract_features,
    _pid_camera_count_fingerprint,
    _validate_loaded_siglip2,
    load_dataset_bundle,
    load_transformers_siglip2,
)
from t2c_reid.model import T2CReIDModel
from t2c_reid.ortho import (
    DEFAULT_ORTHO_ATTN_DIM,
    DEFAULT_ORTHO_DROPOUT,
    DEFAULT_ORTHO_MAX_STRENGTH,
    DEFAULT_ORTHO_NUM_HEADS,
    DEFAULT_ORTHO_WARMUP_EPOCHS,
    ORTHO_MODE_ADAPTIVE,
    NuisanceSubspaceProjector,
    NuisanceSubspaceProjectorConfig,
    OrthoStrengthSchedule,
)
from t2c_reid.precision import PrecisionController, resolve_precision
from t2c_reid.prompts import PromptBank, PromptConfig
from t2c_reid.retrieval import (
    FUSED_RETRIEVAL,
    IMAGE_ONLY_RETRIEVAL,
    require_retrieval_mode,
)
from t2c_reid.siglip2_backbone import (
    DEFAULT_VISION_PART_SPLITS,
    VISION_POOL_MAP,
    TransformersSiglip2ImageEncoder,
    TransformersSiglip2TextEncoder,
)
from t2c_reid.transforms import Siglip2ImageTransform

DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20)
RETRIEVAL_MODEL_PREFIX = "retrieval_model."


def interpolate_vision_state_dict(
    finetuned_state: Mapping[str, torch.Tensor],
    pretrained_state: Mapping[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Return ``(1 - alpha) * theta_ft + alpha * theta_0`` for floating tensors."""

    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"alpha must be a real number, got {type(alpha).__name__}")
    alpha_value = float(alpha)
    if not math.isfinite(alpha_value) or not 0.0 <= alpha_value <= 1.0:
        raise ValueError(f"alpha must be finite and in [0.0, 1.0], got {alpha!r}")
    if set(finetuned_state) != set(pretrained_state):
        missing = sorted(set(finetuned_state) - set(pretrained_state))
        unexpected = sorted(set(pretrained_state) - set(finetuned_state))
        raise ValueError(
            f"vision_model state_dict key mismatch (missing={missing[:5]}, unexpected={unexpected[:5]})"
        )

    blended: dict[str, torch.Tensor] = {}
    for key, ft_tensor in finetuned_state.items():
        pt_tensor = pretrained_state[key]
        if ft_tensor.shape != pt_tensor.shape:
            raise ValueError(
                f"vision_model tensor {key!r} shape mismatch: "
                f"finetuned={tuple(ft_tensor.shape)}, pretrained={tuple(pt_tensor.shape)}"
            )
        if not ft_tensor.is_floating_point():
            blended[key] = ft_tensor.detach().clone()
        elif alpha_value == 0.0:
            blended[key] = ft_tensor.detach().clone()
        elif alpha_value == 1.0:
            blended[key] = pt_tensor.detach().to(
                device=ft_tensor.device, dtype=ft_tensor.dtype, copy=True
            )
        else:
            ft_fp32 = ft_tensor.detach().float()
            pt_fp32 = pt_tensor.detach().to(device=ft_tensor.device, dtype=torch.float32)
            blended[key] = (
                (1.0 - alpha_value) * ft_fp32 + alpha_value * pt_fp32
            ).to(dtype=ft_tensor.dtype)
    return blended


def probe_wise_ft(
    *,
    checkpoint_path: Path,
    data_root: Path,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    validation_holdout_ids: int | None = None,
    validation_holdout_seed: int | None = None,
    use_ema: bool = True,
    retrieval_mode: str | None = None,
    precision_name: str = "auto",
    device_name: str = "cuda",
    eval_batch_size: int = 128,
    num_workers: int = 4,
    rust_data_threads: int = 2,
    data_backend: str = "rust",
    evaluation_backend: str = "rust",
    evaluation_chunk_size: int = 256,
    sie_coe: float = 0.0,
    siglip2_loader: Siglip2Loader | None = None,
) -> dict[str, Any]:
    """Evaluate WiSE-FT vision weight interpolation across ``alphas`` (read-only)."""

    if not alphas:
        raise ValueError("alphas must contain at least one interpolation weight")
    parsed_alphas = tuple(float(a) for a in alphas)
    for alpha in parsed_alphas:
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be finite and in [0.0, 1.0], got {alpha!r}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint payload must be a mapping")
    stage = payload.get("stage")
    if stage != "stage2":
        raise ValueError(f"WiSE-FT probe requires a stage2 checkpoint, got stage={stage!r}")
    meta = payload.get("checkpoint_metadata")
    if not isinstance(meta, Mapping):
        raise ValueError("checkpoint is missing SigLIP 2 checkpoint_metadata")
    model_state = payload.get("model_state")
    if not isinstance(model_state, Mapping):
        raise ValueError("checkpoint is missing model_state")

    dataset = str(meta["dataset"])
    model_id = str(meta["model_id"])
    raw_image_size = meta["image_size"]
    image_size = (int(raw_image_size[0]), int(raw_image_size[1]))

    ckpt_holdout_ids = meta.get("validation_holdout_ids")
    ckpt_holdout_seed = meta.get("validation_holdout_seed")
    resolved_holdout_ids = (
        int(ckpt_holdout_ids)
        if validation_holdout_ids is None and ckpt_holdout_ids is not None
        else (20 if validation_holdout_ids is None else int(validation_holdout_ids))
    )
    resolved_holdout_seed = (
        int(ckpt_holdout_seed)
        if validation_holdout_seed is None and ckpt_holdout_seed is not None
        else (0 if validation_holdout_seed is None else int(validation_holdout_seed))
    )
    if dataset == "prcc":
        if ckpt_holdout_ids is not None and resolved_holdout_ids != int(ckpt_holdout_ids):
            raise ValueError(
                f"validation_holdout_ids mismatch: checkpoint={ckpt_holdout_ids!r}, "
                f"requested={resolved_holdout_ids!r}"
            )
        if (
            resolved_holdout_ids > 0
            and ckpt_holdout_seed is not None
            and resolved_holdout_seed != int(ckpt_holdout_seed)
        ):
            raise ValueError(
                f"validation_holdout_seed mismatch: checkpoint={ckpt_holdout_seed!r}, "
                f"requested={resolved_holdout_seed!r}"
            )

    backend_data = require_data_backend(data_backend)
    backend_eval = require_evaluation_backend(evaluation_backend)
    device = torch.device(device_name)
    precision = PrecisionController(resolve_precision(precision_name, device))

    loader = load_transformers_siglip2 if siglip2_loader is None else siglip2_loader
    loaded = loader(model_id)
    spec = _validate_loaded_siglip2(loaded, image_size)
    pretrained_vision_state = {
        key: value.detach().cpu().clone()
        for key, value in loaded.model.vision_model.state_dict().items()
    }

    eval_transform = Siglip2ImageTransform(loaded.image_processor, image_size=image_size)
    data = load_dataset_bundle(
        JobDataConfig(
            dataset=dataset,
            root=data_root,
            validation_holdout_ids=resolved_holdout_ids,
            validation_holdout_seed=resolved_holdout_seed,
        ),
        eval_transform,
        backend=backend_data,
    )
    actual_fingerprint = _pid_camera_count_fingerprint(data.identity_camera_counts)
    expected_fingerprint = meta.get("pid_camera_count_fingerprint")
    if expected_fingerprint is not None and actual_fingerprint != expected_fingerprint:
        raise ValueError(
            "dataset split pid_camera_count_fingerprint does not match checkpoint "
            f"(data={actual_fingerprint!r}, checkpoint={expected_fingerprint!r})"
        )

    global_prompt = model_state.get("retrieval_model.prompt_bank.global_prompt")
    if not isinstance(global_prompt, torch.Tensor) or global_prompt.ndim != 2:
        raise ValueError("checkpoint model_state is missing retrieval_model.prompt_bank.global_prompt")
    context_length = int(global_prompt.shape[0])
    reid_head = (
        "bnneck" if "retrieval_model.feature_head.bn.weight" in model_state else "linear"
    )
    has_sie = "retrieval_model.image_encoder.sie_embedding.weight" in model_state
    if has_sie and sie_coe == 0.0:
        raise ValueError(
            "checkpoint contains SIE camera embeddings; pass a non-zero --sie-coe"
        )
    if not has_sie and sie_coe != 0.0:
        raise ValueError("checkpoint does not contain SIE embeddings but --sie-coe != 0")

    beta = float(meta.get("beta", 0.1))
    beta_warmup_epochs = int(meta.get("beta_warmup_epochs", 0))
    stage2_first_epoch = int(
        meta.get("stage2_first_epoch", int(meta.get("stage1_epochs", 0)) + 1)
    )
    epoch = int(payload.get("epoch", stage2_first_epoch))
    effective_beta = BetaSchedule(
        beta=beta,
        warmup_epochs=beta_warmup_epochs,
        first_epoch=stage2_first_epoch,
    ).effective_beta(max(1, epoch - stage2_first_epoch + 1))

    resolved_retrieval_mode = require_retrieval_mode(
        (IMAGE_ONLY_RETRIEVAL if effective_beta == 0.0 else FUSED_RETRIEVAL)
        if retrieval_mode is None
        else retrieval_mode
    )

    vision_pool_mode = str(meta.get("vision_pool_mode", VISION_POOL_MAP))
    vision_part_splits = tuple(
        float(v) for v in meta.get("vision_part_splits", DEFAULT_VISION_PART_SPLITS)
    )
    vision_multilayer_indices = tuple(
        int(v) for v in meta.get("vision_multilayer_indices", ())
    )

    prompt_bank = PromptBank(
        PromptConfig(
            num_cameras=data.num_cameras,
            num_train_ids=data.num_train_ids,
            context_length=context_length,
            embedding_dim=spec.text_hidden_dim,
        )
    )
    image_encoder = TransformersSiglip2ImageEncoder(
        loaded.model,
        num_cameras=data.num_cameras,
        sie_coe=sie_coe,
        vision_pool_mode=vision_pool_mode,
        vision_part_splits=vision_part_splits,
        vision_multilayer_indices=vision_multilayer_indices,
    )
    text_encoder = TransformersSiglip2TextEncoder(
        loaded.model,
        context_length=context_length,
        bos_token_id=spec.bos_token_id,
        eos_token_id=spec.eos_token_id,
        pad_token_id=spec.pad_token_id,
        prefix_token_ids=_encode_template_token_ids(
            loaded.tokenizer, PROMPT_TEMPLATE_PREFIX
        ),
        suffix_token_ids=_encode_template_token_ids(
            loaded.tokenizer, PROMPT_TEMPLATE_SUFFIX
        ),
        left_padding=spec.text_padding_side == "left",
        include_bos_token=spec.include_bos_token,
        mask_padding=spec.mask_text_padding,
    )
    ortho_rank = int(meta.get("ortho_nuisance_rank", 0))
    ortho_mode = str(meta.get("ortho_mode", ORTHO_MODE_ADAPTIVE))
    nuisance_projector = (
        NuisanceSubspaceProjector(
            torch.zeros((ortho_rank, spec.feature_dim), dtype=torch.float32),
            NuisanceSubspaceProjectorConfig(
                feature_dim=spec.feature_dim,
                rank=ortho_rank,
                mode=ortho_mode,
                attn_dim=int(meta.get("ortho_attn_dim", DEFAULT_ORTHO_ATTN_DIM)),
                num_heads=int(meta.get("ortho_num_heads", DEFAULT_ORTHO_NUM_HEADS)),
                dropout=float(meta.get("ortho_dropout", DEFAULT_ORTHO_DROPOUT)),
                detach_tokens=bool(meta.get("ortho_detach_tokens", True)),
                detach_projection=bool(meta.get("ortho_detach_projection", False)),
                project_text=bool(meta.get("ortho_project_text", True)),
                spectral_momentum=float(meta.get("ortho_spectral_momentum", 0.8)),
            ),
            prior_cov=(
                torch.zeros((spec.feature_dim, spec.feature_dim), dtype=torch.float32)
                if ortho_mode in ("spectral", "spectral_post")
                else None
            ),
        )
        if ortho_rank > 0
        else None
    )
    retrieval_model = T2CReIDModel(
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        prompt_bank=prompt_bank,
        beta=effective_beta,
        feature_head=_build_feature_head(reid_head, spec.feature_dim),
        nuisance_projector=nuisance_projector,
    )
    if ortho_rank > 0:
        if ortho_mode == "spectral_post":
            retrieval_model.ortho_strength = float(
                meta.get("ortho_max_strength", DEFAULT_ORTHO_MAX_STRENGTH)
            )
        else:
            OrthoStrengthSchedule(
                max_strength=float(meta.get("ortho_max_strength", DEFAULT_ORTHO_MAX_STRENGTH)),
                warmup_epochs=int(meta.get("ortho_warmup_epochs", DEFAULT_ORTHO_WARMUP_EPOCHS)),
                first_epoch=stage2_first_epoch,
            ).apply(retrieval_model, epoch)

    retrieval_state = {
        key.removeprefix(RETRIEVAL_MODEL_PREFIX): value
        for key, value in model_state.items()
        if isinstance(key, str) and key.startswith(RETRIEVAL_MODEL_PREFIX)
    }
    retrieval_model.load_state_dict(retrieval_state, strict=True)

    if use_ema:
        aux = payload.get("auxiliary_state")
        ema_state = aux.get("model_ema") if isinstance(aux, Mapping) else None
        if not isinstance(ema_state, Mapping) or not isinstance(
            ema_state.get("shadow"), Mapping
        ):
            raise ValueError(
                "checkpoint has no model_ema state; pass --no-use-ema to evaluate live weights"
            )
        _apply_ema_shadow(retrieval_model, ema_state["shadow"])

    retrieval_model = retrieval_model.to(device)
    retrieval_model.eval()

    # Cache camera text once when using fused mode; prompts & text_model stay fixed.
    if resolved_retrieval_mode == FUSED_RETRIEVAL:
        camera_ids = torch.arange(data.num_cameras, device=device)
        with torch.no_grad(), precision.autocast():
            cache = retrieval_model.encode_inference_text(camera_ids)
        retrieval_model.set_inference_text_cache(cache.detach())

    vision_model = retrieval_model.image_encoder.siglip2_model.vision_model
    finetuned_vision_state = {
        key: value.detach().cpu().clone()
        for key, value in vision_model.state_dict().items()
    }

    query_loader = _eval_loader(
        data.query,
        batch_size=eval_batch_size,
        num_workers=num_workers,
        rust_data_threads=rust_data_threads,
        pin_memory=device.type == "cuda",
    )
    gallery_loader = _eval_loader(
        data.gallery,
        batch_size=eval_batch_size,
        num_workers=num_workers,
        rust_data_threads=rust_data_threads,
        pin_memory=device.type == "cuda",
    )
    extra_query_loaders = tuple(
        (
            name,
            _eval_loader(
                ds,
                batch_size=eval_batch_size,
                num_workers=num_workers,
                rust_data_threads=rust_data_threads,
                pin_memory=device.type == "cuda",
            ),
        )
        for name, ds in data.extra_queries
    )

    results: list[dict[str, Any]] = []
    try:
        for alpha in parsed_alphas:
            blended_state = interpolate_vision_state_dict(
                finetuned_vision_state, pretrained_vision_state, alpha
            )
            vision_model.load_state_dict(blended_state, strict=True)
            with_image_only = resolved_retrieval_mode == FUSED_RETRIEVAL
            query_feats = _extract_features(
                retrieval_model,  # type: ignore[arg-type]
                query_loader,
                device,
                resolved_retrieval_mode,
                precision,
                with_image_only=with_image_only,
            )
            gallery_feats = _extract_features(
                retrieval_model,  # type: ignore[arg-type]
                gallery_loader,
                device,
                resolved_retrieval_mode,
                precision,
                with_image_only=with_image_only,
            )
            primary = evaluate_reid(
                query_feats.features,
                gallery_feats.features,
                query_ids=query_feats.person_ids,
                gallery_ids=gallery_feats.person_ids,
                query_cams=query_feats.camera_ids,
                gallery_cams=gallery_feats.camera_ids,
                ranks=DEFAULT_RANKS,
                backend=backend_eval,
                query_chunk_size=evaluation_chunk_size,
            )
            entry: dict[str, Any] = {
                "alpha": alpha,
                "mAP": float(primary.map),
                **{f"rank_{rank}": float(primary.cmc[rank]) for rank in DEFAULT_RANKS},
            }
            if query_feats.image_only is not None and gallery_feats.image_only is not None:
                image_only = evaluate_reid(
                    query_feats.image_only.features,
                    gallery_feats.image_only.features,
                    query_ids=query_feats.image_only.person_ids,
                    gallery_ids=gallery_feats.image_only.person_ids,
                    query_cams=query_feats.image_only.camera_ids,
                    gallery_cams=gallery_feats.image_only.camera_ids,
                    ranks=DEFAULT_RANKS,
                    backend=backend_eval,
                    query_chunk_size=evaluation_chunk_size,
                )
                entry["image_only_mAP"] = float(image_only.map)
                for rank in DEFAULT_RANKS:
                    entry[f"image_only_rank_{rank}"] = float(image_only.cmc[rank])
            for name, loader in extra_query_loaders:
                extra_feats = _extract_features(
                    retrieval_model,  # type: ignore[arg-type]
                    loader,
                    device,
                    resolved_retrieval_mode,
                    precision,
                    with_image_only=with_image_only,
                )
                extra_metrics = evaluate_reid(
                    extra_feats.features,
                    gallery_feats.features,
                    query_ids=extra_feats.person_ids,
                    gallery_ids=gallery_feats.person_ids,
                    query_cams=extra_feats.camera_ids,
                    gallery_cams=gallery_feats.camera_ids,
                    ranks=DEFAULT_RANKS,
                    backend=backend_eval,
                    query_chunk_size=evaluation_chunk_size,
                )
                entry[f"{name}_mAP"] = float(extra_metrics.map)
                for rank in DEFAULT_RANKS:
                    entry[f"{name}_rank_{rank}"] = float(extra_metrics.cmc[rank])
            results.append(entry)
    finally:
        vision_model.load_state_dict(finetuned_vision_state, strict=True)

    best = max(results, key=lambda item: item["mAP"])
    return {
        "checkpoint": str(checkpoint_path),
        "epoch": epoch,
        "dataset": dataset,
        "model_id": model_id,
        "image_size": list(image_size),
        "validation_holdout_ids": resolved_holdout_ids,
        "validation_holdout_seed": resolved_holdout_seed,
        "use_ema": bool(use_ema),
        "reid_head": reid_head,
        "retrieval_mode": resolved_retrieval_mode,
        "beta": effective_beta,
        "precision": precision.policy.resolved,
        "alphas": list(parsed_alphas),
        "best_alpha": best["alpha"],
        "best_mAP": best["mAP"],
        "results": results,
    }


def _apply_ema_shadow(
    retrieval_model: torch.nn.Module,
    shadow: Mapping[str, torch.Tensor],
) -> None:
    named_tensors: dict[str, torch.Tensor] = dict(retrieval_model.named_parameters())
    named_tensors.update(retrieval_model.named_buffers())
    with torch.no_grad():
        for name, tensor in shadow.items():
            if name not in named_tensors:
                raise ValueError(
                    f"checkpoint model_ema shadow key {name!r} is missing from retrieval_model"
                )
            target = named_tensors[name]
            if not isinstance(tensor, torch.Tensor) or tensor.shape != target.shape:
                raise ValueError(
                    f"checkpoint model_ema tensor {name!r} does not match shape {tuple(target.shape)}"
                )
            target.copy_(tensor.detach().to(device=target.device, dtype=target.dtype))


def _eval_loader(
    dataset: Any,
    *,
    batch_size: int,
    num_workers: int,
    rust_data_threads: int,
    pin_memory: bool,
) -> DataLoader:
    collate_fn = (
        RustReIDBatchCollator(dataset.transform_config, threads=rust_data_threads)
        if isinstance(dataset, ReIDMetadataDataset)
        else collate_reid_batches
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/prcc"))
    parser.add_argument("--validation-holdout-ids", type=int, default=None)
    parser.add_argument("--validation-holdout-seed", type=int, default=None)
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=list(DEFAULT_ALPHAS),
        help="Interpolation weights toward pretrained vision_model (0=fine-tuned, 1=pretrained).",
    )
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate EMA shadow weights (default: True; pass --no-use-ema for live weights).",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=(FUSED_RETRIEVAL, IMAGE_ONLY_RETRIEVAL),
        default=None,
    )
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--rust-data-threads", type=int, default=2)
    parser.add_argument("--data-backend", default="rust")
    parser.add_argument("--evaluation-backend", default="rust")
    parser.add_argument("--evaluation-chunk-size", type=int, default=256)
    parser.add_argument("--sie-coe", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    summary = probe_wise_ft(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        alphas=args.alphas,
        validation_holdout_ids=args.validation_holdout_ids,
        validation_holdout_seed=args.validation_holdout_seed,
        use_ema=args.use_ema,
        retrieval_mode=args.retrieval_mode,
        precision_name=args.precision,
        device_name=args.device,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        rust_data_threads=args.rust_data_threads,
        data_backend=args.data_backend,
        evaluation_backend=args.evaluation_backend,
        evaluation_chunk_size=args.evaluation_chunk_size,
        sie_coe=args.sie_coe,
    )
    rendered = json.dumps(summary, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
