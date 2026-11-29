"""Loss functions used by the T2C-ReID training design."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from t2c_reid.features import l2_normalize

DEFAULT_LOGIT_SCALE = 1.0
DEFAULT_LOGIT_BIAS = 0.0
DEFAULT_MARGIN = 0.3
DEFAULT_TRIPLET_METRIC = "euclidean"
DEFAULT_TRIPLET_SOFT_SCALE = 10.0
DEFAULT_COSINE_MARGIN_SCALE = 30.0
DEFAULT_COSINE_MARGIN = 0.30
ARCFACE_CLAMP_EPS = 1e-6
DEFAULT_SUPCON_TEMPERATURE = 0.07
DEFAULT_SUPCON_CROSS_CAMERA_BOOST = 1.0
SUPPORTED_COSINE_MARGIN_MODES = frozenset({"cosface", "arcface"})
SUPPORTED_TRIPLET_METRICS = frozenset({"euclidean", "cosine"})


def supervised_siglip_loss(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    person_ids: torch.Tensor,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
    logit_bias: float = DEFAULT_LOGIT_BIAS,
) -> torch.Tensor:
    """Native SigLIP pairwise loss with every same-identity pair positive.

    PK batches repeat identities. The positive matrix therefore uses identity
    equality instead of the diagonal-only target used during generic SigLIP
    pretraining.
    """

    if image_features.shape != text_features.shape:
        raise ValueError("image_features and text_features must have identical shapes")
    _validate_person_ids(person_ids, image_features.shape[0])
    positives = person_ids.unsqueeze(0) == person_ids.unsqueeze(1)
    return _siglip_pairwise_loss(
        image_features,
        text_features,
        positives,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
    )


def siglip_identity_anchor_loss(
    image_features: torch.Tensor,
    text_anchors: torch.Tensor,
    person_ids: torch.Tensor,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
    logit_bias: float = DEFAULT_LOGIT_BIAS,
) -> torch.Tensor:
    """Native SigLIP loss against the text anchors of every train identity."""

    if image_features.ndim != 2:
        raise ValueError("image_features must be a rank-2 tensor")
    if text_anchors.ndim != 2:
        raise ValueError("text_anchors must be a rank-2 tensor")
    if image_features.shape[1] != text_anchors.shape[1]:
        raise ValueError(
            "image_features and text_anchors must share the feature dimension"
        )
    _validate_person_ids(person_ids, image_features.shape[0])
    num_anchors = text_anchors.shape[0]
    if torch.any(person_ids < 0) or torch.any(person_ids >= num_anchors):
        raise ValueError(f"person_ids contains indices outside [0, {num_anchors})")
    anchor_ids = torch.arange(num_anchors, device=person_ids.device)
    positives = person_ids.unsqueeze(1) == anchor_ids.unsqueeze(0)
    return _siglip_pairwise_loss(
        image_features,
        text_anchors,
        positives,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
    )


def _siglip_pairwise_loss(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    positives: torch.Tensor,
    *,
    logit_scale: float,
    logit_bias: float,
) -> torch.Tensor:
    if image_features.ndim != 2 or text_features.ndim != 2:
        raise ValueError("SigLIP features must both be rank-2 tensors")
    expected_shape = (image_features.shape[0], text_features.shape[0])
    if tuple(positives.shape) != expected_shape:
        raise ValueError(f"positive mask must have shape {expected_shape}")
    if positives.dtype != torch.bool:
        raise ValueError("positive mask must be boolean")

    # Normalize and score in FP32 even under autocast. This is the numerically
    # sensitive part of SigLIP's all-pairs logsigmoid objective.
    with torch.autocast(device_type=image_features.device.type, enabled=False):
        image = l2_normalize(image_features.float())
        text = l2_normalize(text_features.float())
        logits = float(logit_scale) * (image @ text.T) + float(logit_bias)
        signs = torch.where(
            positives,
            torch.ones((), dtype=logits.dtype, device=logits.device),
            -torch.ones((), dtype=logits.dtype, device=logits.device),
        )
        return -F.logsigmoid(signs * logits).sum(dim=1).mean()


@dataclass(frozen=True)
class TripletLossResult:
    loss: torch.Tensor
    # Detached share of valid anchors whose hinge is still positive. Near zero
    # means the margin is inert at the current feature scale.
    active_fraction: torch.Tensor


def batch_hard_triplet_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    margin: float = DEFAULT_MARGIN,
    metric: str = DEFAULT_TRIPLET_METRIC,
    *,
    soft_margin: bool = False,
    soft_scale: float = DEFAULT_TRIPLET_SOFT_SCALE,
    camera_ids: torch.Tensor | None = None,
    cross_camera_positives: bool = False,
) -> torch.Tensor:
    return batch_hard_triplet(
        features,
        labels,
        margin,
        metric,
        soft_margin=soft_margin,
        soft_scale=soft_scale,
        camera_ids=camera_ids,
        cross_camera_positives=cross_camera_positives,
    ).loss


def batch_hard_triplet(
    features: torch.Tensor,
    labels: torch.Tensor,
    margin: float = DEFAULT_MARGIN,
    metric: str = DEFAULT_TRIPLET_METRIC,
    *,
    soft_margin: bool = False,
    soft_scale: float = DEFAULT_TRIPLET_SOFT_SCALE,
    camera_ids: torch.Tensor | None = None,
    cross_camera_positives: bool = False,
) -> TripletLossResult:
    _validate_triplet_inputs(features, labels, camera_ids=camera_ids)
    margin_value = _validate_finite_float(margin, "margin")
    soft_scale_value = _validate_positive_float(soft_scale, "soft_scale")
    # Autocast matmul rounding can cancel nearby squared distances and erase
    # their gradients after clamping. Mining must use the same FP32 distances.
    with torch.autocast(device_type=features.device.type, enabled=False):
        distances = _pairwise_distances(features.float(), metric)
        losses, active, valid = _anchor_losses(
            distances,
            labels,
            margin_value,
            soft_margin=soft_margin,
            soft_scale=soft_scale_value,
            camera_ids=camera_ids,
            cross_camera_positives=cross_camera_positives,
        )
    # One host sync per call to honour the documented error. The per-anchor
    # loop this replaced synced once per sample, which dominated step time at
    # ReID-sized PK batches.
    if not bool(torch.any(valid)):
        raise ValueError(
            "batch_hard_triplet_loss requires at least one valid positive and negative"
        )
    valid_losses = losses[valid]
    return TripletLossResult(
        loss=valid_losses.mean(),
        active_fraction=active[valid].float().mean().detach(),
    )


class BatchHardTripletLoss(torch.nn.Module):
    """Module wrapper for batch-hard triplet loss with optional soft-margin & cross-camera mining."""

    def __init__(
        self,
        margin: float = DEFAULT_MARGIN,
        metric: str = DEFAULT_TRIPLET_METRIC,
        soft_margin: bool = False,
        soft_scale: float = DEFAULT_TRIPLET_SOFT_SCALE,
        cross_camera_positives: bool = False,
    ):
        super().__init__()
        if metric not in SUPPORTED_TRIPLET_METRICS:
            raise ValueError(f"unsupported triplet metric: {metric!r}")
        self.margin = _validate_finite_float(margin, "margin")
        self.metric = metric
        self.soft_margin = bool(soft_margin)
        self.soft_scale = _validate_positive_float(soft_scale, "soft_scale")
        self.cross_camera_positives = bool(cross_camera_positives)

    def forward_with_stats(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
        cross_camera_positives: bool | None = None,
    ) -> TripletLossResult:
        use_cross_camera = (
            self.cross_camera_positives
            if cross_camera_positives is None
            else bool(cross_camera_positives)
        )
        return batch_hard_triplet(
            features,
            labels,
            margin=self.margin,
            metric=self.metric,
            soft_margin=self.soft_margin,
            soft_scale=self.soft_scale,
            camera_ids=camera_ids,
            cross_camera_positives=use_cross_camera,
        )

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
        cross_camera_positives: bool | None = None,
    ) -> torch.Tensor:
        return self.forward_with_stats(
            features,
            labels,
            camera_ids=camera_ids,
            cross_camera_positives=cross_camera_positives,
        ).loss


class CosineMarginClassifier(torch.nn.Module):
    """Normalized cosine margin classifier supporting CosFace and ArcFace.

    Normalization, cosine similarity, angular/additive margin adjustment, and
    logit scaling always execute in FP32 with autocast disabled.
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        mode: str = "cosface",
        scale: float = DEFAULT_COSINE_MARGIN_SCALE,
        margin: float = DEFAULT_COSINE_MARGIN,
    ):
        super().__init__()
        self.in_features = _validate_positive_int(in_features, "in_features")
        self.num_classes = _validate_positive_int(num_classes, "num_classes")
        if mode not in SUPPORTED_COSINE_MARGIN_MODES:
            raise ValueError(
                f"mode must be one of {sorted(SUPPORTED_COSINE_MARGIN_MODES)}, got {mode!r}"
            )
        self.mode = mode
        self.scale = _validate_positive_float(scale, "scale")
        margin_value = _validate_finite_float(margin, "margin")
        if margin_value < 0.0:
            raise ValueError(f"margin must be >= 0.0, got {margin!r}")
        if mode == "arcface" and margin_value >= math.pi:
            raise ValueError(
                f"arcface margin must be in [0.0, pi), got {margin!r}"
            )
        self.margin = margin_value
        self._arcface_th = math.cos(math.pi - margin_value)
        self._arcface_mm = math.sin(math.pi - margin_value) * margin_value
        self.weight = torch.nn.Parameter(torch.empty(self.num_classes, self.in_features))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(
        self,
        features: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("features must be a rank-2 tensor")
        if features.shape[1] != self.in_features:
            raise ValueError(
                f"features dimension {features.shape[1]} does not match "
                f"in_features {self.in_features}"
            )
        if targets is not None:
            if targets.dtype != torch.long or targets.ndim != 1:
                raise ValueError("targets must be a rank-1 torch.long tensor")
            if targets.shape[0] != features.shape[0]:
                raise ValueError("targets must match the feature batch size")
            if targets.numel() > 0 and (
                bool(torch.any(targets < 0))
                or bool(torch.any(targets >= self.num_classes))
            ):
                raise ValueError(
                    f"targets contains indices outside [0, {self.num_classes})"
                )

        with torch.autocast(device_type=features.device.type, enabled=False):
            norm_features = F.normalize(features.float(), p=2.0, dim=-1)
            norm_weight = F.normalize(self.weight.float(), p=2.0, dim=-1)
            cosine = norm_features @ norm_weight.T
            if targets is None or self.margin == 0.0:
                return self.scale * cosine
            if self.mode == "cosface":
                one_hot = F.one_hot(targets, num_classes=self.num_classes).to(
                    dtype=cosine.dtype
                )
                return self.scale * (cosine - self.margin * one_hot)
            target_idx = targets.unsqueeze(1)
            target_cos = cosine.gather(1, target_idx)
            clamped = target_cos.clamp(
                -1.0 + ARCFACE_CLAMP_EPS, 1.0 - ARCFACE_CLAMP_EPS
            )
            phi = torch.cos(torch.acos(clamped) + self.margin)
            fallback = target_cos - self._arcface_mm
            target_logits = torch.where(target_cos > self._arcface_th, phi, fallback)
            logits = cosine.scatter(1, target_idx, target_logits)
            return self.scale * logits


class SupervisedContrastiveLoss(torch.nn.Module):
    """FP32 multi-positive supervised contrastive loss with cross-camera boost."""

    def __init__(
        self,
        temperature: float = DEFAULT_SUPCON_TEMPERATURE,
        cross_camera_boost: float = DEFAULT_SUPCON_CROSS_CAMERA_BOOST,
    ):
        super().__init__()
        self.temperature = _validate_positive_float(temperature, "temperature")
        self.cross_camera_boost = _validate_positive_float(
            cross_camera_boost, "cross_camera_boost"
        )

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_triplet_inputs(features, labels, camera_ids=camera_ids)
        batch_size = features.shape[0]
        with torch.autocast(device_type=features.device.type, enabled=False):
            normed = l2_normalize(features.float())
            if batch_size < 2:
                return normed.sum() * 0.0
            logits = (normed @ normed.T) / self.temperature
            self_mask = torch.eye(batch_size, dtype=torch.bool, device=features.device)
            lse = torch.logsumexp(
                logits.masked_fill(self_mask, -math.inf), dim=1, keepdim=True
            )
            log_prob = logits - lse
            same_identity = labels.unsqueeze(0) == labels.unsqueeze(1)
            positive_mask = same_identity & ~self_mask
            if camera_ids is not None and self.cross_camera_boost != 1.0:
                diff_camera = camera_ids.unsqueeze(0) != camera_ids.unsqueeze(1)
                pos_weights = torch.where(
                    positive_mask & diff_camera,
                    torch.full(
                        (),
                        self.cross_camera_boost,
                        dtype=logits.dtype,
                        device=logits.device,
                    ),
                    positive_mask.to(dtype=logits.dtype),
                )
            else:
                pos_weights = positive_mask.to(dtype=logits.dtype)
            weight_sum = pos_weights.sum(dim=1)
            valid = weight_sum > 0
            if not bool(torch.any(valid)):
                return normed.sum() * 0.0
            per_anchor = (
                -(pos_weights[valid] * log_prob[valid]).sum(dim=1)
                / weight_sum[valid]
            )
            return per_anchor.mean()


def _pairwise_distances(features: torch.Tensor, metric: str) -> torch.Tensor:
    if metric == "euclidean":
        squared_norms = features.pow(2).sum(dim=1)
        squared = (
            squared_norms.unsqueeze(1)
            + squared_norms.unsqueeze(0)
            - 2.0 * features @ features.T
        )
        return squared.clamp_min(1e-12).sqrt()
    if metric == "cosine":
        return 1.0 - l2_normalize(features) @ l2_normalize(features).T
    raise ValueError(f"unsupported triplet metric: {metric!r}")


def _anchor_losses(
    distances: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
    *,
    soft_margin: bool = False,
    soft_scale: float = DEFAULT_TRIPLET_SOFT_SCALE,
    camera_ids: torch.Tensor | None = None,
    cross_camera_positives: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-hard loss per anchor, hinge activity mask, and valid anchor mask.

    Rows without a valid positive or negative still produce a finite entry, so
    the caller must drop them with the returned mask rather than trusting the
    value. Sentinels are finite (not +/-inf) so an all-masked row cannot turn
    into a NaN in the backward pass.
    """

    same_identity = labels.unsqueeze(0) == labels.unsqueeze(1)
    self_mask = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    positive_mask = same_identity & ~self_mask
    if cross_camera_positives and camera_ids is not None:
        diff_camera = camera_ids.unsqueeze(0) != camera_ids.unsqueeze(1)
        cross_camera_pos = positive_mask & diff_camera
        has_cross_camera = torch.any(cross_camera_pos, dim=1, keepdim=True)
        positive_mask = torch.where(has_cross_camera, cross_camera_pos, positive_mask)
    negative_mask = ~same_identity
    valid = torch.any(positive_mask, dim=1) & torch.any(negative_mask, dim=1)

    # Quarter of the dtype maximum: far beyond any real distance, yet small
    # enough that ``hardest_positive - hardest_negative`` cannot overflow to
    # -inf on an invalid row even in FP16.
    unreachable = torch.finfo(distances.dtype).max / 4.0
    hardest_positive = (
        distances.masked_fill(~positive_mask, -unreachable).max(dim=1).values
    )
    hardest_negative = (
        distances.masked_fill(~negative_mask, unreachable).min(dim=1).values
    )
    diff = hardest_positive - hardest_negative
    if soft_margin:
        safe_diff = diff.masked_fill(~valid, 0.0)
        losses = F.softplus(soft_scale * safe_diff) / soft_scale
        active = (diff + margin) > 0
    else:
        losses = F.relu(diff + margin)
        active = losses > 0
    return losses, active, valid


def _validate_person_ids(person_ids: torch.Tensor, batch_size: int) -> None:
    if person_ids.dtype != torch.long or person_ids.ndim != 1:
        raise ValueError("person_ids must be a rank-1 torch.long tensor")
    if person_ids.shape[0] != batch_size:
        raise ValueError("person_ids must match the feature batch size")


def _validate_triplet_inputs(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    camera_ids: torch.Tensor | None = None,
) -> None:
    if features.ndim != 2:
        raise ValueError("features must be a rank-2 tensor")
    if labels.dtype != torch.long or labels.ndim != 1:
        raise ValueError("labels must be a rank-1 torch.long tensor")
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must have the same batch size")
    if camera_ids is not None:
        if camera_ids.dtype != torch.long or camera_ids.ndim != 1:
            raise ValueError("camera_ids must be a rank-1 torch.long tensor")
        if camera_ids.shape[0] != features.shape[0]:
            raise ValueError("camera_ids must match the feature batch size")


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _validate_positive_float(value: float, name: str) -> float:
    result = _validate_finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {value!r}")
    return result
