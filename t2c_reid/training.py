"""Stage-1 and Stage-2 loss wiring for T2C-ReID.

Stage-1 aligns image features with identity-aware prompt features. Stage-2
combines ReID, all-identity SigLIP alignment, camera-aware cross-modal TFC,
and optional SupCon, part-auxiliary, and CAL losses::

    L_total = L_id + L_triplet + alignment_weight * L_alignment + tfc_weight * L_TFC
              [+ supcon_weight * L_supcon]
              [+ part_aux_loss_weight * L_part_aux]
              [+ L_clothes + clothes_adversarial_weight * L_CAL]

The bracketed clothes terms exist only when a clothes classifier is supplied;
``L_clothes`` trains the classifier on detached features and never reaches the
backbone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import torch
from torch.nn import functional as F

from t2c_reid.clothes import ClothesClassifier
from t2c_reid.features import l2_normalize
from t2c_reid.losses import (
    DEFAULT_SUPCON_CROSS_CAMERA_BOOST,
    DEFAULT_SUPCON_TEMPERATURE,
    DEFAULT_TRIPLET_SOFT_SCALE,
    CosineMarginClassifier,
    SupervisedContrastiveLoss,
    batch_hard_triplet,
    siglip_identity_anchor_loss,
    supervised_siglip_loss,
)
from t2c_reid.model import T2CReIDModel
from t2c_reid.ortho import (
    DEFAULT_ORTHO_BIO_WEIGHT,
    DEFAULT_ORTHO_DELTA_WEIGHT,
    DEFAULT_ORTHO_PRIOR_WEIGHT,
    RawVisualPrototypeBank,
)
from t2c_reid.tfc import (
    DEFAULT_CLASS_BALANCE_BETA,
    DEFAULT_CONTRAST_TEMPERATURE,
    DEFAULT_CROSS_CAMERA_WEIGHT,
    DEFAULT_CROSS_MODAL_WEIGHT,
    DEFAULT_GLOBAL_WEIGHT,
    DEFAULT_LOCAL_WEIGHT,
    DEFAULT_TAIL_MOMENTUM,
    DEFAULT_TRANSFER_REG_WEIGHT,
    CameraAwareTFCBank,
    CameraAwareTFCLossConfig,
)

DEFAULT_LOGIT_SCALE = 1.0
DEFAULT_LOGIT_BIAS = 0.0
DEFAULT_TRIPLET_MARGIN = 0.3
DEFAULT_TRIPLET_METRIC = "euclidean"
DEFAULT_TFC_WEIGHT = 1.0
DEFAULT_ALIGNMENT_WEIGHT = 1.0
DEFAULT_LABEL_SMOOTHING = 0.0
DEFAULT_ID_LOGIT_SCALE = 1.0
DEFAULT_PART_AUX_INDICES: tuple[int, ...] = (0, 2)


class PartAuxHead(torch.nn.Module):
    """Training-only BNNeck + identity classifier for one spatial part stripe."""

    def __init__(
        self,
        feature_head: torch.nn.Module,
        classifier: torch.nn.Module,
    ):
        super().__init__()
        self.feature_head = feature_head
        self.classifier = classifier


@dataclass(frozen=True)
class TrainingBatch:
    images: torch.Tensor
    camera_ids: torch.Tensor
    person_ids: torch.Tensor


@dataclass(frozen=True)
class Stage1LossConfig:
    logit_scale: float = DEFAULT_LOGIT_SCALE
    logit_bias: float = DEFAULT_LOGIT_BIAS


@dataclass(frozen=True)
class Stage2LossConfig:
    logit_scale: float = DEFAULT_LOGIT_SCALE
    logit_bias: float = DEFAULT_LOGIT_BIAS
    triplet_margin: float = DEFAULT_TRIPLET_MARGIN
    triplet_metric: str = DEFAULT_TRIPLET_METRIC
    tfc_weight: float = DEFAULT_TFC_WEIGHT
    alignment_weight: float = DEFAULT_ALIGNMENT_WEIGHT
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING
    id_logit_scale: float = DEFAULT_ID_LOGIT_SCALE
    tfc_tail_momentum: float = DEFAULT_TAIL_MOMENTUM
    tfc_class_balance_beta: float = DEFAULT_CLASS_BALANCE_BETA
    tfc_local_weight: float = DEFAULT_LOCAL_WEIGHT
    tfc_global_weight: float = DEFAULT_GLOBAL_WEIGHT
    tfc_cross_modal_weight: float = DEFAULT_CROSS_MODAL_WEIGHT
    tfc_cross_modal_space: str = "post_neck"
    tfc_cross_camera_weight: float = DEFAULT_CROSS_CAMERA_WEIGHT
    tfc_contrast_temperature: float = DEFAULT_CONTRAST_TEMPERATURE
    tfc_transfer_reg_weight: float = DEFAULT_TRANSFER_REG_WEIGHT
    classifier_dropout: float = 0.0
    triplet_soft_margin: bool = False
    triplet_soft_scale: float = DEFAULT_TRIPLET_SOFT_SCALE
    triplet_cross_camera_positives: bool = False
    supcon_weight: float = 0.0
    supcon_temperature: float = DEFAULT_SUPCON_TEMPERATURE
    supcon_cross_camera_boost: float = DEFAULT_SUPCON_CROSS_CAMERA_BOOST
    part_aux_loss_weight: float = 0.0
    part_aux_indices: tuple[int, ...] = DEFAULT_PART_AUX_INDICES
    ortho_loss_weight: float = 0.0
    ortho_delta_weight: float = DEFAULT_ORTHO_DELTA_WEIGHT
    ortho_bio_weight: float = DEFAULT_ORTHO_BIO_WEIGHT
    ortho_prior_weight: float = DEFAULT_ORTHO_PRIOR_WEIGHT

    def __post_init__(self) -> None:
        if self.tfc_cross_modal_space not in ("post_neck", "pre_neck"):
            raise ValueError("tfc_cross_modal_space must be post_neck or pre_neck")
        if (
            not math.isfinite(self.classifier_dropout)
            or not 0.0 <= self.classifier_dropout < 1.0
        ):
            raise ValueError("classifier_dropout must be finite and in [0.0, 1.0)")
        if not math.isfinite(self.triplet_soft_scale) or self.triplet_soft_scale <= 0.0:
            raise ValueError("triplet_soft_scale must be finite and positive")
        if not math.isfinite(self.supcon_weight) or self.supcon_weight < 0.0:
            raise ValueError("supcon_weight must be finite and non-negative")
        if not math.isfinite(self.supcon_temperature) or self.supcon_temperature <= 0.0:
            raise ValueError("supcon_temperature must be finite and positive")
        if (
            not math.isfinite(self.supcon_cross_camera_boost)
            or self.supcon_cross_camera_boost <= 0.0
        ):
            raise ValueError("supcon_cross_camera_boost must be finite and positive")
        if (
            not math.isfinite(self.part_aux_loss_weight)
            or self.part_aux_loss_weight < 0.0
        ):
            raise ValueError("part_aux_loss_weight must be finite and non-negative")
        for value, name in (
            (self.ortho_loss_weight, "ortho_loss_weight"),
            (self.ortho_delta_weight, "ortho_delta_weight"),
            (self.ortho_bio_weight, "ortho_bio_weight"),
            (self.ortho_prior_weight, "ortho_prior_weight"),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if isinstance(self.part_aux_indices, (str, bytes)):
            raise ValueError("part_aux_indices must be a sequence of non-negative integers")
        indices = tuple(self.part_aux_indices)
        seen: set[int] = set()
        for idx in indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                raise ValueError(
                    f"part_aux_indices entries must be non-negative integers, got {idx!r}"
                )
            if idx in seen:
                raise ValueError(
                    f"part_aux_indices must not contain duplicates, got {indices!r}"
                )
            seen.add(idx)
        if self.part_aux_loss_weight > 0.0 and not indices:
            raise ValueError("part_aux_loss_weight > 0 requires non-empty part_aux_indices")
        object.__setattr__(self, "part_aux_indices", indices)

    def tfc_loss_config(self) -> CameraAwareTFCLossConfig:
        return CameraAwareTFCLossConfig(
            local_weight=self.tfc_local_weight,
            global_weight=self.tfc_global_weight,
            cross_modal_weight=self.tfc_cross_modal_weight,
            cross_camera_weight=self.tfc_cross_camera_weight,
            contrast_temperature=self.tfc_contrast_temperature,
            transfer_reg_weight=self.tfc_transfer_reg_weight,
        )


@dataclass(frozen=True)
class Stage2LossInputs:
    classifier: torch.nn.Module
    tfc_bank: CameraAwareTFCBank
    anchors: torch.Tensor
    config: Stage2LossConfig = field(default_factory=Stage2LossConfig)
    clothes_classifier: ClothesClassifier | None = None
    part_aux_heads: Sequence[torch.nn.Module] | None = None
    raw_prototype_bank: RawVisualPrototypeBank | None = None


@dataclass(frozen=True)
class Stage1LossBreakdown:
    alignment: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.alignment


@dataclass(frozen=True)
class Stage2LossBreakdown:
    alignment: torch.Tensor
    identity: torch.Tensor
    triplet: torch.Tensor
    triplet_active_fraction: torch.Tensor
    tfc: torch.Tensor
    tfc_local: torch.Tensor
    tfc_global: torch.Tensor
    tfc_cross_modal: torch.Tensor
    tfc_cross_camera: torch.Tensor
    tfc_transfer_regularization: torch.Tensor
    tfc_cross_camera_coverage: torch.Tensor
    tfc_weight: float
    alignment_weight: float
    clothes: torch.Tensor
    clothes_adversarial: torch.Tensor
    clothes_accuracy: torch.Tensor
    clothes_adversarial_weight: float = 0.0
    supcon: torch.Tensor | None = None
    supcon_weight: float = 0.0
    part_aux: torch.Tensor | None = None
    part_aux_loss_weight: float = 0.0
    ortho: torch.Tensor | None = None
    ortho_delta: torch.Tensor | None = None
    ortho_bio: torch.Tensor | None = None
    ortho_prior: torch.Tensor | None = None
    ortho_delta_coverage: torch.Tensor | None = None
    ortho_nuisance_energy: torch.Tensor | None = None
    ortho_loss_weight: float = 0.0
    ortho_strength: float = 0.0

    @property
    def total(self) -> torch.Tensor:
        total = (
            self.identity
            + self.triplet
            + self.alignment_weight * self.alignment
            + self.tfc_weight * self.tfc
            + self.clothes
            + self.clothes_adversarial_weight * self.clothes_adversarial
        )
        if self.supcon is not None and self.supcon_weight != 0.0:
            total = total + self.supcon_weight * self.supcon
        if self.part_aux is not None and self.part_aux_loss_weight != 0.0:
            total = total + self.part_aux_loss_weight * self.part_aux
        if self.ortho is not None and self.ortho_loss_weight != 0.0:
            total = total + self.ortho_loss_weight * self.ortho
        return total


def stage1_alignment_loss(
    model: T2CReIDModel,
    batch: TrainingBatch,
    config: Stage1LossConfig,
) -> Stage1LossBreakdown:
    visual = model.encode_visual(batch.images, batch.camera_ids)
    return stage1_alignment_loss_from_visual(
        model,
        visual,
        camera_ids=batch.camera_ids,
        person_ids=batch.person_ids,
        config=config,
    )


def stage1_alignment_loss_from_visual(
    model: T2CReIDModel,
    visual: torch.Tensor,
    camera_ids: torch.Tensor,
    person_ids: torch.Tensor,
    config: Stage1LossConfig,
) -> Stage1LossBreakdown:
    """Stage-1 alignment from a precomputed normalized image feature."""

    text = model.encode_training_text(camera_ids, person_ids)
    alignment = supervised_siglip_loss(
        visual,
        text,
        person_ids,
        logit_scale=config.logit_scale,
        logit_bias=config.logit_bias,
    )
    return Stage1LossBreakdown(alignment=alignment)


def stage2_loss_breakdown(
    model: T2CReIDModel,
    batch: TrainingBatch,
    inputs: Stage2LossInputs,
) -> Stage2LossBreakdown:
    """Compute Stage-2 losses from one image forward."""

    outputs = model.forward_stage2(batch.images, batch.camera_ids, batch.person_ids)
    visual_metric = outputs.get("visual_ortho", outputs["visual_raw"])
    cls_features = outputs["bn"]
    if inputs.config.classifier_dropout > 0.0:
        cls_features = F.dropout(
            cls_features,
            p=inputs.config.classifier_dropout,
            training=model.training,
        )
    logits = _classifier_logits(
        inputs.classifier,
        cls_features,
        batch.person_ids,
        id_logit_scale=inputs.config.id_logit_scale,
    )
    alignment = siglip_identity_anchor_loss(
        outputs["visual"],
        inputs.anchors,
        batch.person_ids,
        logit_scale=inputs.config.logit_scale,
        logit_bias=inputs.config.logit_bias,
    )
    identity = F.cross_entropy(
        logits,
        batch.person_ids,
        label_smoothing=inputs.config.label_smoothing,
    )
    triplet = batch_hard_triplet(
        visual_metric,
        batch.person_ids,
        inputs.config.triplet_margin,
        metric=inputs.config.triplet_metric,
        soft_margin=inputs.config.triplet_soft_margin,
        soft_scale=inputs.config.triplet_soft_scale,
        camera_ids=(
            batch.camera_ids if inputs.config.triplet_cross_camera_positives else None
        ),
        cross_camera_positives=inputs.config.triplet_cross_camera_positives,
    )
    if inputs.config.supcon_weight > 0.0:
        supcon = SupervisedContrastiveLoss(
            temperature=inputs.config.supcon_temperature,
            cross_camera_boost=inputs.config.supcon_cross_camera_boost,
        )(visual_metric, batch.person_ids, camera_ids=batch.camera_ids)
    else:
        supcon = visual_metric.float().sum() * 0.0
    part_aux = _part_aux_loss(inputs, outputs, batch)
    clothes = _clothes_terms(inputs.clothes_classifier, outputs["bn"], batch)
    ortho = _ortho_terms(model, inputs, outputs, batch)

    if inputs.config.tfc_weight == 0.0:
        zero = outputs["retrieval"].float().sum() * 0.0
        return Stage2LossBreakdown(
            alignment=alignment,
            identity=identity,
            triplet=triplet.loss,
            triplet_active_fraction=triplet.active_fraction,
            tfc=zero,
            tfc_local=zero,
            tfc_global=zero,
            tfc_cross_modal=zero,
            tfc_cross_camera=zero,
            tfc_transfer_regularization=zero,
            tfc_cross_camera_coverage=zero.detach(),
            tfc_weight=inputs.config.tfc_weight,
            alignment_weight=inputs.config.alignment_weight,
            supcon=supcon,
            supcon_weight=inputs.config.supcon_weight,
            part_aux=part_aux,
            part_aux_loss_weight=inputs.config.part_aux_loss_weight,
            **clothes,
            **ortho,
        )

    visual = l2_normalize(outputs["bn"])
    text = _encode_tfc_text_teacher(model, batch.camera_ids, batch.person_ids)
    inputs.tfc_bank.update(visual, text, batch.person_ids, batch.camera_ids)
    if inputs.config.tfc_cross_modal_space == "pre_neck":
        cross_modal_visual = (
            l2_normalize(outputs["visual_ortho"])
            if "visual_ortho" in outputs
            else outputs["visual"]
        )
    else:
        cross_modal_visual = visual
    tfc = inputs.tfc_bank.loss(
        outputs["retrieval"],
        cross_modal_visual,
        batch.person_ids,
        batch.camera_ids,
        beta=model.beta,
        config=inputs.config.tfc_loss_config(),
    )
    return Stage2LossBreakdown(
        alignment=alignment,
        identity=identity,
        triplet=triplet.loss,
        triplet_active_fraction=triplet.active_fraction,
        tfc=tfc.total,
        tfc_local=tfc.local,
        tfc_global=tfc.global_center,
        tfc_cross_modal=tfc.cross_modal,
        tfc_cross_camera=tfc.cross_camera,
        tfc_transfer_regularization=tfc.transfer_regularization,
        tfc_cross_camera_coverage=tfc.cross_camera_coverage,
        tfc_weight=inputs.config.tfc_weight,
        alignment_weight=inputs.config.alignment_weight,
        supcon=supcon,
        supcon_weight=inputs.config.supcon_weight,
        part_aux=part_aux,
        part_aux_loss_weight=inputs.config.part_aux_loss_weight,
        **clothes,
        **ortho,
    )


def _classifier_logits(
    classifier: torch.nn.Module,
    features: torch.Tensor,
    person_ids: torch.Tensor,
    *,
    id_logit_scale: float,
) -> torch.Tensor:
    if isinstance(classifier, CosineMarginClassifier):
        if id_logit_scale != 1.0:
            raise ValueError(
                "id_logit_scale must be 1.0 when using CosineMarginClassifier"
            )
        return classifier(features, targets=person_ids)
    return classifier(features) * id_logit_scale


def _part_aux_loss(
    inputs: Stage2LossInputs,
    outputs: dict[str, Any],
    batch: TrainingBatch,
) -> torch.Tensor:
    if inputs.config.part_aux_loss_weight == 0.0:
        return outputs["visual_raw"].float().sum() * 0.0
    part_feats = outputs.get("part_feats")
    if not isinstance(part_feats, Sequence) or not part_feats:
        raise ValueError(
            "part_aux_loss_weight > 0 requires model.forward_stage2 to expose "
            "non-empty 'part_feats' (enable vision_pool_mode='part_map')"
        )
    if inputs.part_aux_heads is None:
        raise ValueError(
            "part_aux_loss_weight > 0 requires Stage2LossInputs.part_aux_heads"
        )
    if len(inputs.part_aux_heads) != len(inputs.config.part_aux_indices):
        raise ValueError(
            f"part_aux_heads length ({len(inputs.part_aux_heads)}) must match "
            f"part_aux_indices length ({len(inputs.config.part_aux_indices)})"
        )
    losses: list[torch.Tensor] = []
    for head, part_idx in zip(
        inputs.part_aux_heads, inputs.config.part_aux_indices, strict=True
    ):
        if part_idx < 0 or part_idx >= len(part_feats):
            raise ValueError(
                f"part_aux_indices entry {part_idx} is out of range for "
                f"{len(part_feats)} part features"
            )
        feature_head = getattr(head, "feature_head", None)
        part_classifier = getattr(head, "classifier", None)
        if feature_head is None or part_classifier is None:
            raise TypeError(
                "each entry in part_aux_heads must expose feature_head and classifier"
            )
        part_bn = feature_head(part_feats[part_idx])
        part_logits = _classifier_logits(
            part_classifier,
            part_bn,
            batch.person_ids,
            id_logit_scale=inputs.config.id_logit_scale,
        )
        losses.append(
            F.cross_entropy(
                part_logits,
                batch.person_ids,
                label_smoothing=inputs.config.label_smoothing,
            )
        )
    return torch.stack(losses).mean()


def _clothes_terms(
    classifier: ClothesClassifier | None,
    features: torch.Tensor,
    batch: TrainingBatch,
) -> dict[str, torch.Tensor | float]:
    if classifier is None:
        zero = features.float().sum() * 0.0
        return {
            "clothes": zero,
            "clothes_adversarial": zero,
            "clothes_accuracy": zero.detach(),
        }
    terms = classifier.loss(features, batch.person_ids, batch.camera_ids)
    return {
        "clothes": terms.classifier,
        "clothes_adversarial": terms.adversarial,
        "clothes_accuracy": terms.accuracy,
        "clothes_adversarial_weight": classifier.adversarial_weight,
    }


def _ortho_terms(
    model: T2CReIDModel,
    inputs: Stage2LossInputs,
    outputs: dict[str, Any],
    batch: TrainingBatch,
) -> dict[str, torch.Tensor | float]:
    projector = getattr(model, "nuisance_projector", None)
    zero = outputs["visual_raw"].float().sum() * 0.0
    if projector is None or "ortho_basis_u" not in outputs:
        return {
            "ortho": zero,
            "ortho_delta": zero,
            "ortho_bio": zero,
            "ortho_prior": zero,
            "ortho_delta_coverage": zero.detach(),
            "ortho_nuisance_energy": zero.detach(),
            "ortho_loss_weight": 0.0,
            "ortho_strength": 0.0,
        }

    basis_u = outputs["ortho_basis_u"]
    energy = outputs["ortho_nuisance_energy"]
    strength = float(getattr(model, "ortho_strength", 1.0))
    config = inputs.config

    mode = getattr(projector, "mode", None)
    if mode == "spectral_post":
        return {
            "ortho": zero,
            "ortho_delta": zero,
            "ortho_bio": zero,
            "ortho_prior": zero,
            "ortho_delta_coverage": zero.detach(),
            "ortho_nuisance_energy": energy,
            "ortho_loss_weight": 0.0,
            "ortho_strength": strength,
        }

    if mode == "spectral":
        if inputs.raw_prototype_bank is None:
            raise ValueError(
                "ortho_mode='spectral' requires Stage2LossInputs.raw_prototype_bank"
            )
        inputs.raw_prototype_bank.update(
            outputs["visual_raw"], batch.person_ids, batch.camera_ids
        )
        with torch.no_grad():
            geo = inputs.raw_prototype_bank.geometry_loss(
                basis_u.detach(),
                batch.person_ids,
                batch.camera_ids,
                prior_basis=projector.prior_basis,
                delta_weight=1.0,
                bio_weight=1.0,
                prior_weight=1.0,
            )
        return {
            "ortho": zero,
            "ortho_delta": geo.delta.detach(),
            "ortho_bio": geo.bio.detach(),
            "ortho_prior": geo.prior.detach(),
            "ortho_delta_coverage": geo.delta_coverage,
            "ortho_nuisance_energy": energy,
            "ortho_loss_weight": 0.0,
            "ortho_strength": strength,
        }

    if config.ortho_loss_weight == 0.0:
        return {
            "ortho": zero,
            "ortho_delta": zero,
            "ortho_bio": zero,
            "ortho_prior": zero,
            "ortho_delta_coverage": zero.detach(),
            "ortho_nuisance_energy": energy,
            "ortho_loss_weight": 0.0,
            "ortho_strength": strength,
        }

    uses_prototypes = config.ortho_delta_weight > 0.0 or config.ortho_bio_weight > 0.0
    if uses_prototypes:
        if inputs.raw_prototype_bank is None:
            raise ValueError(
                "ortho_delta_weight > 0 or ortho_bio_weight > 0 requires "
                "Stage2LossInputs.raw_prototype_bank"
            )
        inputs.raw_prototype_bank.update(
            outputs["visual_raw"], batch.person_ids, batch.camera_ids
        )
        geo = inputs.raw_prototype_bank.geometry_loss(
            basis_u,
            batch.person_ids,
            batch.camera_ids,
            prior_basis=projector.prior_basis,
            delta_weight=config.ortho_delta_weight,
            bio_weight=config.ortho_bio_weight,
            prior_weight=config.ortho_prior_weight,
        )
        return {
            "ortho": geo.total,
            "ortho_delta": geo.delta,
            "ortho_bio": geo.bio,
            "ortho_prior": geo.prior,
            "ortho_delta_coverage": geo.delta_coverage,
            "ortho_nuisance_energy": energy,
            "ortho_loss_weight": config.ortho_loss_weight,
            "ortho_strength": strength,
        }

    prior_loss = (
        projector.prior_loss(basis_u)
        if config.ortho_prior_weight > 0.0
        else basis_u.float().sum() * 0.0
    )
    return {
        "ortho": config.ortho_prior_weight * prior_loss,
        "ortho_delta": zero,
        "ortho_bio": zero,
        "ortho_prior": prior_loss,
        "ortho_delta_coverage": zero.detach(),
        "ortho_nuisance_energy": energy,
        "ortho_loss_weight": config.ortho_loss_weight,
        "ortho_strength": strength,
    }


def _encode_tfc_text_teacher(
    model: T2CReIDModel,
    camera_ids: torch.Tensor,
    person_ids: torch.Tensor,
) -> torch.Tensor:
    """Encode exact training prompts without gradients or text-tower dropout."""

    siglip2_model = getattr(model.text_encoder, "siglip2_model", None)
    text_tower = getattr(siglip2_model, "text_model", None)
    was_training = bool(getattr(text_tower, "training", False))
    if isinstance(text_tower, torch.nn.Module):
        text_tower.eval()
    try:
        with torch.no_grad():
            text = model.encode_training_text(camera_ids, person_ids)
            return model.project_nuisance_text(text).detach()
    finally:
        if isinstance(text_tower, torch.nn.Module):
            text_tower.train(was_training)
