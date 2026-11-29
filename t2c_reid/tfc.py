"""Camera-aware cross-modal Training-time Feature Centralization."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from t2c_reid.features import l2_normalize

MIN_MOMENTUM = 0.0
MAX_MOMENTUM = 1.0
DEFAULT_TAIL_MOMENTUM = 0.9
DEFAULT_CLASS_BALANCE_BETA = 0.9999
DEFAULT_LOCAL_WEIGHT = 1.0
DEFAULT_GLOBAL_WEIGHT = 1.0
DEFAULT_CROSS_MODAL_WEIGHT = 0.5
DEFAULT_CROSS_CAMERA_WEIGHT = 0.1
DEFAULT_CONTRAST_TEMPERATURE = 0.07
DEFAULT_TRANSFER_REG_WEIGHT = 0.01
DEFAULT_CROSS_CAMERA_WEIGHTING = "learned"
DEFAULT_CROSS_CAMERA_HARD_ALPHA = 2.0
DEFAULT_CROSS_MODAL_MODE = "cosine"
DEFAULT_CROSS_MODAL_TEMPERATURE = 0.07
CENTERED_TEXT_NORM_EPS = 1e-6
CAMERA_PRIOR_SMOOTHING = 1.0
CROSS_CAMERA_WEIGHTING_MODES = ("learned", "uniform", "inverse_hard")
CROSS_MODAL_MODES = ("cosine", "centered_cosine", "infonce")
TFC_VERSION = "camera_aware_cross_modal_v2"
TFC_VERSION_V3 = "camera_aware_cross_modal_v3"


def resolve_tfc_version(
    camera_groups: Sequence[int] | None = None,
    global_exclude_self_camera: bool = False,
    cross_camera_weighting: str = DEFAULT_CROSS_CAMERA_WEIGHTING,
    cross_modal_mode: str = DEFAULT_CROSS_MODAL_MODE,
    *,
    cross_camera_hard_alpha: float = DEFAULT_CROSS_CAMERA_HARD_ALPHA,
    cross_modal_temperature: float = DEFAULT_CROSS_MODAL_TEMPERATURE,
) -> str:
    """Return the v2 version when all v3 options are at legacy defaults, else v3."""

    if camera_groups is not None:
        _validate_camera_groups_values(camera_groups)
    _validate_bool(global_exclude_self_camera, "global_exclude_self_camera")
    _validate_cross_camera_weighting(cross_camera_weighting)
    _validate_cross_camera_hard_alpha(cross_camera_hard_alpha)
    _validate_cross_modal_mode(cross_modal_mode)
    _validate_cross_modal_temperature(cross_modal_temperature)
    if (
        camera_groups is not None
        or global_exclude_self_camera
        or cross_camera_weighting != DEFAULT_CROSS_CAMERA_WEIGHTING
        or cross_modal_mode != DEFAULT_CROSS_MODAL_MODE
    ):
        return TFC_VERSION_V3
    return TFC_VERSION


@dataclass(frozen=True)
class CameraAwareTFCLossConfig:
    local_weight: float = DEFAULT_LOCAL_WEIGHT
    global_weight: float = DEFAULT_GLOBAL_WEIGHT
    cross_modal_weight: float = DEFAULT_CROSS_MODAL_WEIGHT
    cross_camera_weight: float = DEFAULT_CROSS_CAMERA_WEIGHT
    contrast_temperature: float = DEFAULT_CONTRAST_TEMPERATURE
    transfer_reg_weight: float = DEFAULT_TRANSFER_REG_WEIGHT

    def __post_init__(self) -> None:
        weights = (
            self.local_weight,
            self.global_weight,
            self.cross_modal_weight,
            self.cross_camera_weight,
            self.transfer_reg_weight,
        )
        if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
            raise ValueError("TFC loss weights must be finite and non-negative")
        if not math.isfinite(self.contrast_temperature) or self.contrast_temperature <= 0.0:
            raise ValueError("TFC contrast temperature must be finite and positive")

    @property
    def main_weight_sum(self) -> float:
        return (
            self.local_weight
            + self.global_weight
            + self.cross_modal_weight
            + self.cross_camera_weight
        )


@dataclass(frozen=True)
class CameraAwareTFCLossBreakdown:
    local: torch.Tensor
    global_center: torch.Tensor
    cross_modal: torch.Tensor
    cross_camera: torch.Tensor
    transfer_regularization: torch.Tensor
    cross_camera_coverage: torch.Tensor
    config: CameraAwareTFCLossConfig

    @property
    def total(self) -> torch.Tensor:
        config = self.config
        if config.main_weight_sum == 0.0:
            main = self.local * 0.0
        else:
            main = (
                config.local_weight * self.local
                + config.global_weight * self.global_center
                + config.cross_modal_weight * self.cross_modal
                + config.cross_camera_weight * self.cross_camera
            ) / config.main_weight_sum
        return main + config.transfer_reg_weight * self.transfer_regularization


@dataclass
class _PairSnapshot:
    visual_center: torch.Tensor
    text_center: torch.Tensor
    visual_initialized: torch.Tensor
    text_initialized: torch.Tensor


@dataclass
class _IdentitySnapshot:
    visual_center: torch.Tensor
    text_center: torch.Tensor
    visual_initialized: torch.Tensor
    text_initialized: torch.Tensor


class CameraAwareTFCBank(torch.nn.Module):
    """EMA visual/text prototypes indexed by training identity and camera."""

    def __init__(
        self,
        identity_counts: torch.Tensor,
        identity_camera_counts: torch.Tensor,
        feature_dim: int,
        head_momentum: float,
        tail_momentum: float = DEFAULT_TAIL_MOMENTUM,
        class_balance_beta: float = DEFAULT_CLASS_BALANCE_BETA,
        camera_groups: Sequence[int] | None = None,
        global_exclude_self_camera: bool = False,
        cross_camera_weighting: str = DEFAULT_CROSS_CAMERA_WEIGHTING,
        cross_camera_hard_alpha: float = DEFAULT_CROSS_CAMERA_HARD_ALPHA,
        cross_modal_mode: str = DEFAULT_CROSS_MODAL_MODE,
        cross_modal_temperature: float = DEFAULT_CROSS_MODAL_TEMPERATURE,
    ):
        super().__init__()
        counts, pair_counts = _validate_statistics(identity_counts, identity_camera_counts)
        _validate_shape(counts.shape[0], pair_counts.shape[1], feature_dim)
        _validate_momenta(head_momentum, tail_momentum)
        _validate_class_balance_beta(class_balance_beta)
        num_train_ids = counts.shape[0]
        num_cameras = pair_counts.shape[1]
        validated_groups, dense_group_ids, num_camera_groups = _validate_camera_groups(
            camera_groups, num_cameras
        )
        _validate_bool(global_exclude_self_camera, "global_exclude_self_camera")
        _validate_cross_camera_weighting(cross_camera_weighting)
        _validate_cross_camera_hard_alpha(cross_camera_hard_alpha)
        _validate_cross_modal_mode(cross_modal_mode)
        _validate_cross_modal_temperature(cross_modal_temperature)

        local_shape = (num_train_ids, num_cameras, feature_dim)
        global_shape = (num_train_ids, feature_dim)
        momenta = _identity_momenta(counts, head_momentum, tail_momentum)
        class_weights = _effective_number_weights(counts, class_balance_beta)
        camera_active = pair_counts.sum(dim=0) > 0
        camera_prior = _camera_cooccurrence_prior(pair_counts, camera_active)
        group_one_hot = F.one_hot(
            dense_group_ids, num_classes=num_camera_groups
        ).to(dtype=torch.float32)

        self.feature_dim = int(feature_dim)
        self.head_momentum = float(head_momentum)
        self.tail_momentum = float(tail_momentum)
        self.class_balance_beta = float(class_balance_beta)
        self.camera_groups = validated_groups
        self.global_exclude_self_camera = global_exclude_self_camera
        self.cross_camera_weighting = cross_camera_weighting
        self.cross_camera_hard_alpha = float(cross_camera_hard_alpha)
        self.cross_modal_mode = cross_modal_mode
        self.cross_modal_temperature = float(cross_modal_temperature)
        self.register_buffer("identity_counts", counts)
        self.register_buffer("identity_camera_counts", pair_counts)
        self.register_buffer("identity_momenta", momenta)
        self.register_buffer("class_weights", class_weights)
        self.register_buffer("train_camera_active", camera_active)
        self.register_buffer("camera_prior", camera_prior)
        self.register_buffer("_camera_group_ids", dense_group_ids, persistent=False)
        self.register_buffer("_camera_group_one_hot", group_one_hot, persistent=False)
        self.register_buffer("visual_local_centers", torch.zeros(local_shape, dtype=torch.float32))
        self.register_buffer("text_local_centers", torch.zeros(local_shape, dtype=torch.float32))
        self.register_buffer(
            "visual_local_initialized", torch.zeros(num_train_ids, num_cameras, dtype=torch.bool)
        )
        self.register_buffer(
            "text_local_initialized", torch.zeros(num_train_ids, num_cameras, dtype=torch.bool)
        )
        self.register_buffer("visual_global_centers", torch.zeros(global_shape, dtype=torch.float32))
        self.register_buffer("text_global_centers", torch.zeros(global_shape, dtype=torch.float32))
        self.register_buffer("visual_global_initialized", torch.zeros(num_train_ids, dtype=torch.bool))
        self.register_buffer("text_global_initialized", torch.zeros(num_train_ids, dtype=torch.bool))

        initial_logits = torch.zeros((num_cameras, num_cameras), dtype=torch.float32)
        positive_prior = camera_prior > 0
        initial_logits[positive_prior] = torch.log(camera_prior[positive_prior])
        self.camera_transfer_logits = torch.nn.Parameter(initial_logits)

        self._window_active = False
        self._pair_snapshots: dict[tuple[int, int], _PairSnapshot] = {}
        self._identity_snapshots: dict[int, _IdentitySnapshot] = {}

    @property
    def num_train_ids(self) -> int:
        return int(self.identity_counts.shape[0])

    @property
    def num_cameras(self) -> int:
        return int(self.identity_camera_counts.shape[1])

    @property
    def tfc_version(self) -> str:
        return resolve_tfc_version(
            camera_groups=self.camera_groups,
            global_exclude_self_camera=self.global_exclude_self_camera,
            cross_camera_weighting=self.cross_camera_weighting,
            cross_modal_mode=self.cross_modal_mode,
            cross_camera_hard_alpha=self.cross_camera_hard_alpha,
            cross_modal_temperature=self.cross_modal_temperature,
        )

    def begin_update_window(self) -> None:
        if self._window_active:
            raise RuntimeError("a TFC update window is already active")
        self._window_active = True
        self._pair_snapshots.clear()
        self._identity_snapshots.clear()

    def commit_update_window(self) -> None:
        if not self._window_active:
            return
        self._clear_update_window()

    @torch.no_grad()
    def rollback_update_window(self) -> None:
        if not self._window_active:
            return
        for (person_id, camera_id), snapshot in self._pair_snapshots.items():
            self.visual_local_centers[person_id, camera_id].copy_(snapshot.visual_center)
            self.text_local_centers[person_id, camera_id].copy_(snapshot.text_center)
            self.visual_local_initialized[person_id, camera_id].copy_(snapshot.visual_initialized)
            self.text_local_initialized[person_id, camera_id].copy_(snapshot.text_initialized)
        for person_id, snapshot in self._identity_snapshots.items():
            self.visual_global_centers[person_id].copy_(snapshot.visual_center)
            self.text_global_centers[person_id].copy_(snapshot.text_center)
            self.visual_global_initialized[person_id].copy_(snapshot.visual_initialized)
            self.text_global_initialized[person_id].copy_(snapshot.text_initialized)
        self._clear_update_window()

    @torch.no_grad()
    def update(
        self,
        visual_features: torch.Tensor,
        text_features: torch.Tensor,
        person_ids: torch.Tensor,
        camera_ids: torch.Tensor,
    ) -> None:
        _validate_batch(
            visual_features,
            text_features,
            person_ids,
            camera_ids,
            self.num_train_ids,
            self.num_cameras,
            self.feature_dim,
        )
        if torch.any(self.identity_camera_counts[person_ids, camera_ids] <= 0):
            raise ValueError("TFC batch contains a pid-camera pair absent from the training split")
        with torch.autocast(device_type=visual_features.device.type, enabled=False):
            visual = l2_normalize(visual_features.detach().float())
            text = l2_normalize(text_features.detach().float())
            pairs = torch.stack((person_ids, camera_ids), dim=1)
            affected_ids: set[int] = set()
            for pair in torch.unique(pairs, dim=0):
                person_id = int(pair[0].item())
                camera_id = int(pair[1].item())
                self._snapshot_pair(person_id, camera_id)
                mask = (person_ids == person_id) & (camera_ids == camera_id)
                visual_mean = l2_normalize(visual[mask].mean(dim=0, keepdim=True))[0]
                text_mean = l2_normalize(text[mask].mean(dim=0, keepdim=True))[0]
                momentum = float(self.identity_momenta[person_id].item())
                self._update_local_center(
                    self.visual_local_centers,
                    self.visual_local_initialized,
                    person_id,
                    camera_id,
                    visual_mean,
                    momentum,
                )
                self._update_local_center(
                    self.text_local_centers,
                    self.text_local_initialized,
                    person_id,
                    camera_id,
                    text_mean,
                    momentum,
                )
                affected_ids.add(person_id)

            for person_id in affected_ids:
                self._snapshot_identity(person_id)
                self._refresh_global_center(person_id)

    def loss(
        self,
        retrieval_features: torch.Tensor,
        visual_features: torch.Tensor,
        person_ids: torch.Tensor,
        camera_ids: torch.Tensor,
        beta: float,
        config: CameraAwareTFCLossConfig,
    ) -> CameraAwareTFCLossBreakdown:
        _validate_loss_inputs(
            retrieval_features,
            visual_features,
            person_ids,
            camera_ids,
            self.num_train_ids,
            self.num_cameras,
            self.feature_dim,
            beta,
        )
        if not bool(torch.all(self.visual_local_initialized[person_ids, camera_ids])):
            raise RuntimeError("TFC loss requested before visual local centers were initialized")
        if not bool(torch.all(self.text_local_initialized[person_ids, camera_ids])):
            raise RuntimeError("TFC loss requested before text local centers were initialized")
        if not bool(torch.all(self.visual_global_initialized[person_ids])):
            raise RuntimeError("TFC loss requested before visual global centers were initialized")
        if not bool(torch.all(self.text_global_initialized[person_ids])):
            raise RuntimeError("TFC loss requested before text global centers were initialized")
        with torch.autocast(device_type=retrieval_features.device.type, enabled=False):
            retrieval = l2_normalize(retrieval_features.float())
            visual = l2_normalize(visual_features.float())
            sample_weights = self.class_weights[person_ids].float()
            local_visual = self.visual_local_centers[person_ids, camera_ids].detach()
            local_text = self.text_local_centers[person_ids, camera_ids].detach()
            local_prototypes = _fuse_prototypes(local_visual, local_text, beta)

            local_losses = 1.0 - torch.sum(retrieval * local_prototypes, dim=1)
            local_loss = _weighted_mean(local_losses, sample_weights)
            global_loss = self._global_loss(
                retrieval, person_ids, camera_ids, sample_weights, beta
            )
            cross_modal_loss = self._cross_modal_loss(
                visual, person_ids, camera_ids, sample_weights
            )
            cross_camera_loss, coverage = self._cross_camera_loss(
                retrieval,
                person_ids,
                camera_ids,
                sample_weights,
                beta,
                config.contrast_temperature,
            )
            transfer_regularization = self.transfer_regularization()

        return CameraAwareTFCLossBreakdown(
            local=local_loss,
            global_center=global_loss,
            cross_modal=cross_modal_loss,
            cross_camera=cross_camera_loss,
            transfer_regularization=transfer_regularization,
            cross_camera_coverage=coverage,
            config=config,
        )

    def camera_transfer_log_probabilities(self) -> torch.Tensor:
        log_probabilities = torch.full_like(
            self.camera_transfer_logits, -torch.inf, dtype=torch.float32
        )
        if self.num_cameras < 2:
            return log_probabilities
        for source in range(self.num_cameras):
            targets = self.train_camera_active.clone()
            targets[source] = False
            if not bool(torch.any(targets)) or not bool(self.train_camera_active[source]):
                continue
            log_probabilities[source, targets] = torch.log_softmax(
                self.camera_transfer_logits[source, targets].float(), dim=0
            )
        return log_probabilities

    def camera_transfer_probabilities(self) -> torch.Tensor:
        return torch.exp(self.camera_transfer_log_probabilities())

    def transfer_regularization(self) -> torch.Tensor:
        with torch.autocast(
            device_type=self.camera_transfer_logits.device.type, enabled=False
        ):
            if self.cross_camera_weighting != "learned":
                return self.camera_transfer_logits.float().sum() * 0.0
            log_probabilities = self.camera_transfer_log_probabilities()
            valid = self.camera_prior > 0
            if not bool(torch.any(valid)):
                return self.camera_transfer_logits.float().sum() * 0.0
            terms = self.camera_prior[valid] * (
                torch.log(self.camera_prior[valid]) - log_probabilities[valid]
            )
            valid_rows = torch.any(valid, dim=1).sum().clamp_min(1)
            return terms.sum() / valid_rows

    def _global_loss(
        self,
        retrieval: torch.Tensor,
        person_ids: torch.Tensor,
        camera_ids: torch.Tensor,
        sample_weights: torch.Tensor,
        beta: float,
    ) -> torch.Tensor:
        if not self.global_exclude_self_camera:
            global_visual = self.visual_global_centers[person_ids].detach()
            global_text = self.text_global_centers[person_ids].detach()
            global_prototypes = _fuse_prototypes(global_visual, global_text, beta)
            global_losses = 1.0 - torch.sum(retrieval * global_prototypes, dim=1)
            return _weighted_mean(global_losses, sample_weights)

        sample_groups = self._camera_group_ids[camera_ids]
        other_group_mask = self._camera_group_ids.unsqueeze(0) != sample_groups.unsqueeze(1)
        valid_visual = self.visual_local_initialized[person_ids] & other_group_mask
        valid_text = self.text_local_initialized[person_ids] & other_group_mask
        usable = torch.any(valid_visual, dim=1) & torch.any(valid_text, dim=1)
        rows = torch.nonzero(usable, as_tuple=False).squeeze(1)
        if rows.numel() == 0:
            return retrieval.sum() * 0.0

        row_pids = person_ids[rows]
        visual_weights = self._hierarchical_camera_weights(valid_visual[rows])
        text_weights = self._hierarchical_camera_weights(valid_text[rows])
        visual_centers = self.visual_local_centers[row_pids].detach().float()
        text_centers = self.text_local_centers[row_pids].detach().float()
        target_visual = l2_normalize(
            (visual_weights.unsqueeze(-1) * visual_centers).sum(dim=1)
        )
        target_text = l2_normalize(
            (text_weights.unsqueeze(-1) * text_centers).sum(dim=1)
        )
        global_prototypes = _fuse_prototypes(target_visual, target_text, beta)
        global_losses = 1.0 - torch.sum(retrieval[rows] * global_prototypes, dim=1)
        return _weighted_mean(global_losses, sample_weights[rows])

    def _cross_modal_loss(
        self,
        visual: torch.Tensor,
        person_ids: torch.Tensor,
        camera_ids: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.cross_modal_mode == "cosine":
            local_text = self.text_local_centers[person_ids, camera_ids].detach()
            cross_modal_losses = 1.0 - torch.sum(visual * local_text, dim=1)
            return _weighted_mean(cross_modal_losses, sample_weights)

        init_ids = torch.nonzero(self.text_global_initialized, as_tuple=False).squeeze(1)
        if init_ids.numel() < 2:
            return visual.sum() * 0.0

        text_init = self.text_global_centers[init_ids].detach().float()
        if self.cross_modal_mode == "centered_cosine":
            text_mean = text_init.mean(dim=0, keepdim=True)
            centered_text = l2_normalize(
                self.text_global_centers[person_ids].detach().float() - text_mean,
                eps=CENTERED_TEXT_NORM_EPS,
            )
            cross_modal_losses = 1.0 - torch.sum(visual * centered_text, dim=1)
            return _weighted_mean(cross_modal_losses, sample_weights)

        text_prototypes = l2_normalize(text_init)
        id_to_pos = torch.full(
            (self.num_train_ids,), -1, dtype=torch.long, device=person_ids.device
        )
        id_to_pos[init_ids] = torch.arange(
            init_ids.shape[0], dtype=torch.long, device=person_ids.device
        )
        mapped_targets = id_to_pos[person_ids]
        logits = (visual @ text_prototypes.T) / float(self.cross_modal_temperature)
        per_sample = F.cross_entropy(logits, mapped_targets, reduction="none")
        return _weighted_mean(per_sample, sample_weights)

    def _cross_camera_loss(
        self,
        retrieval: torch.Tensor,
        person_ids: torch.Tensor,
        camera_ids: torch.Tensor,
        sample_weights: torch.Tensor,
        beta: float,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=retrieval.device.type, enabled=False):
            retrieval_fp32 = retrieval.float()
            initialized = self.visual_local_initialized & self.text_local_initialized
            pair_indices = torch.nonzero(initialized, as_tuple=False)
            zero = retrieval_fp32.sum() * 0.0 + self.camera_transfer_logits.float().sum() * 0.0
            if pair_indices.shape[0] == 0:
                return zero, zero.detach()

            pair_person_ids = pair_indices[:, 0]
            pair_camera_ids = pair_indices[:, 1]
            prototypes = _fuse_prototypes(
                self.visual_local_centers[initialized].detach(),
                self.text_local_centers[initialized].detach(),
                beta,
            )

            # Membership masks for the whole micro-batch at once: [B, num_prototypes].
            # These are integer comparisons outside the autograd graph.
            same_identity = pair_person_ids.unsqueeze(0) == person_ids.unsqueeze(1)
            positive_mask = same_identity & (
                pair_camera_ids.unsqueeze(0) != camera_ids.unsqueeze(1)
            )
            negative_mask = ~same_identity

            if self.cross_camera_weighting == "learned":
                transfer_log_probabilities = self.camera_transfer_log_probabilities()
                # Directed transfer weight of every candidate camera as seen from this
                # sample's own camera. Keeps the gradient path into camera_transfer_logits.
                log_weights = transfer_log_probabilities[camera_ids][:, pair_camera_ids]

                # A sample contributes only with at least one cross-camera positive, at
                # least one negative, and finite transfer weights on all its positives.
                usable = (
                    torch.any(positive_mask, dim=1)
                    & torch.any(negative_mask, dim=1)
                    & torch.all(torch.isfinite(log_weights) | ~positive_mask, dim=1)
                )
                # Select before scoring so degenerate rows never enter an autograd op;
                # -inf rows would otherwise produce NaN gradients even after masking.
                # torch.nonzero costs one host sync per batch, replacing the per-sample
                # syncs this loop used to pay.
                rows = torch.nonzero(usable, as_tuple=False).squeeze(1)
                if rows.numel() == 0:
                    return zero, zero.detach()

                positive_mask = positive_mask[rows]
                logits = (retrieval_fp32[rows] @ prototypes.T) / float(temperature)
                log_weights = log_weights[rows]
                log_weights = log_weights - torch.logsumexp(
                    log_weights.masked_fill(~positive_mask, -torch.inf), dim=1, keepdim=True
                )
                numerator = torch.logsumexp(
                    (logits + log_weights).masked_fill(~positive_mask, -torch.inf), dim=1
                )
                negative_log_mass = torch.logsumexp(
                    logits.masked_fill(~negative_mask[rows], -torch.inf), dim=1
                )
                # L = log(P + N) - log(P), with the SAME weighted positive mass P
                # in both terms. Evaluate as softplus(log(N) - log(P)) to avoid
                # cancellation when positives dominate. Every positive score has a
                # non-positive partial derivative, including low-transfer positives.
                losses = torch.logaddexp(
                    torch.zeros_like(numerator), negative_log_mass - numerator
                )
                coverage = torch.tensor(
                    rows.numel() / retrieval_fp32.shape[0],
                    dtype=torch.float32,
                    device=retrieval_fp32.device,
                )
                return _weighted_mean(losses, sample_weights[rows]), coverage

            usable = torch.any(positive_mask, dim=1) & torch.any(negative_mask, dim=1)
            rows = torch.nonzero(usable, as_tuple=False).squeeze(1)
            if rows.numel() == 0:
                return zero, zero.detach()

            positive_mask = positive_mask[rows]
            negative_mask = negative_mask[rows]
            raw_cos = retrieval_fp32[rows] @ prototypes.T
            logits = raw_cos / float(temperature)
            negative_log_mass = torch.logsumexp(
                logits.masked_fill(~negative_mask, -torch.inf), dim=1, keepdim=True
            )

            if self.cross_camera_weighting == "uniform":
                row_pids = person_ids[rows]
                row_cams = camera_ids[rows]
                other_cams = (
                    torch.arange(self.num_cameras, device=initialized.device).unsqueeze(0)
                    != row_cams.unsqueeze(1)
                )
                pos_cam_mask = initialized[row_pids] & other_cams
                cam_weights = self._hierarchical_camera_weights(pos_cam_mask)
                pos_weights = torch.where(
                    positive_mask,
                    cam_weights[:, pair_camera_ids],
                    torch.zeros_like(raw_cos),
                )
            else:
                # "inverse_hard": upweight harder (lower raw-cosine) cross-camera positives.
                hard_logits = (
                    -self.cross_camera_hard_alpha * raw_cos.detach()
                ).masked_fill(~positive_mask, -torch.inf)
                pos_weights = torch.softmax(hard_logits, dim=1)

            # Outside-log multi-positive InfoNCE (SupCon L_out):
            # L = sum_{j in P} w_j * softplus(log(N) - s_j).
            # Every positive score has partial derivative -w_j * sigmoid(log(N) - s_j) <= 0,
            # so harder positives always receive stronger gradients than easier positives.
            per_positive_losses = torch.logaddexp(
                torch.zeros_like(logits), negative_log_mass - logits
            )
            losses = torch.sum(
                pos_weights * per_positive_losses.masked_fill(~positive_mask, 0.0), dim=1
            )
            coverage = torch.tensor(
                rows.numel() / retrieval_fp32.shape[0],
                dtype=torch.float32,
                device=retrieval_fp32.device,
            )
            return (
                _weighted_mean(losses, sample_weights[rows])
                + self.camera_transfer_logits.float().sum() * 0.0,
                coverage,
            )

    def _hierarchical_camera_weights(self, mask: torch.Tensor) -> torch.Tensor:
        """Compute equal-group, then equal-within-group weights over True cameras."""

        mask_bool = mask.bool()
        mask_f = mask_bool.to(dtype=torch.float32)
        group_one_hot = self._camera_group_one_hot.float()
        group_counts = mask_f @ group_one_hot
        cam_group_counts = group_counts @ group_one_hot.T
        raw_weights = torch.where(
            mask_bool,
            1.0 / cam_group_counts.clamp_min(1.0),
            torch.zeros_like(mask_f),
        )
        weight_sum = raw_weights.sum(dim=-1, keepdim=True)
        return torch.where(
            weight_sum > 0.0,
            raw_weights / weight_sum.clamp_min(1e-12),
            torch.zeros_like(raw_weights),
        )

    def _weighted_local_mean(
        self, centers: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if self.camera_groups is None:
            return centers[mask].float().mean(dim=0, keepdim=True)
        weights = self._hierarchical_camera_weights(mask)
        return (weights.unsqueeze(-1) * centers.float()).sum(dim=0, keepdim=True)

    @staticmethod
    def _update_local_center(
        centers: torch.Tensor,
        initialized: torch.Tensor,
        person_id: int,
        camera_id: int,
        observation: torch.Tensor,
        momentum: float,
    ) -> None:
        if bool(initialized[person_id, camera_id]):
            updated = momentum * centers[person_id, camera_id] + (1.0 - momentum) * observation
            centers[person_id, camera_id] = l2_normalize(updated.unsqueeze(0))[0]
        else:
            centers[person_id, camera_id] = observation
            initialized[person_id, camera_id] = True

    def _refresh_global_center(self, person_id: int) -> None:
        visual_mask = self.visual_local_initialized[person_id]
        text_mask = self.text_local_initialized[person_id]
        if bool(torch.any(visual_mask)):
            visual_mean = self._weighted_local_mean(
                self.visual_local_centers[person_id], visual_mask
            )
            self.visual_global_centers[person_id] = l2_normalize(visual_mean)[0]
            self.visual_global_initialized[person_id] = True
        if bool(torch.any(text_mask)):
            text_mean = self._weighted_local_mean(
                self.text_local_centers[person_id], text_mask
            )
            self.text_global_centers[person_id] = l2_normalize(text_mean)[0]
            self.text_global_initialized[person_id] = True

    def _snapshot_pair(self, person_id: int, camera_id: int) -> None:
        key = (person_id, camera_id)
        if not self._window_active or key in self._pair_snapshots:
            return
        self._pair_snapshots[key] = _PairSnapshot(
            visual_center=self.visual_local_centers[person_id, camera_id].clone(),
            text_center=self.text_local_centers[person_id, camera_id].clone(),
            visual_initialized=self.visual_local_initialized[person_id, camera_id].clone(),
            text_initialized=self.text_local_initialized[person_id, camera_id].clone(),
        )

    def _snapshot_identity(self, person_id: int) -> None:
        if not self._window_active or person_id in self._identity_snapshots:
            return
        self._identity_snapshots[person_id] = _IdentitySnapshot(
            visual_center=self.visual_global_centers[person_id].clone(),
            text_center=self.text_global_centers[person_id].clone(),
            visual_initialized=self.visual_global_initialized[person_id].clone(),
            text_initialized=self.text_global_initialized[person_id].clone(),
        )

    def _clear_update_window(self) -> None:
        self._window_active = False
        self._pair_snapshots.clear()
        self._identity_snapshots.clear()

    def get_extra_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "version": 1,
            "feature_dim": self.feature_dim,
            "head_momentum": self.head_momentum,
            "tail_momentum": self.tail_momentum,
            "class_balance_beta": self.class_balance_beta,
        }
        if self.tfc_version == TFC_VERSION_V3:
            state.update(
                {
                    "tfc_version": TFC_VERSION_V3,
                    "camera_groups": self.camera_groups,
                    "global_exclude_self_camera": self.global_exclude_self_camera,
                    "cross_camera_weighting": self.cross_camera_weighting,
                    "cross_camera_hard_alpha": self.cross_camera_hard_alpha,
                    "cross_modal_mode": self.cross_modal_mode,
                    "cross_modal_temperature": self.cross_modal_temperature,
                }
            )
        return state

    def set_extra_state(self, state: dict[str, Any]) -> None:
        expected = self.get_extra_state()
        if state != expected:
            raise ValueError(f"incompatible Camera-aware TFC state: checkpoint={state!r}, run={expected!r}")


def _identity_momenta(
    counts: torch.Tensor,
    head_momentum: float,
    tail_momentum: float,
) -> torch.Tensor:
    log_counts = torch.log(counts.to(dtype=torch.float64))
    minimum = log_counts.min()
    maximum = log_counts.max()
    if bool(maximum == minimum):
        rarity = torch.zeros_like(log_counts)
    else:
        rarity = 1.0 - (log_counts - minimum) / (maximum - minimum)
    return (head_momentum + rarity * (tail_momentum - head_momentum)).float()


def _effective_number_weights(counts: torch.Tensor, beta: float) -> torch.Tensor:
    if beta == 0.0:
        return torch.ones_like(counts, dtype=torch.float32)
    beta64 = torch.tensor(beta, dtype=torch.float64)
    denominator = -torch.expm1(counts.to(dtype=torch.float64) * torch.log(beta64))
    weights = (1.0 - beta64) / denominator
    weights = weights / weights.mean()
    return weights.float()


def _camera_cooccurrence_prior(
    pair_counts: torch.Tensor,
    camera_active: torch.Tensor,
) -> torch.Tensor:
    num_cameras = pair_counts.shape[1]
    prior = torch.zeros((num_cameras, num_cameras), dtype=torch.float32)
    if int(camera_active.sum().item()) < 2:
        return prior
    observed = (pair_counts > 0).to(dtype=torch.float64)
    cooccurrence = observed.T @ observed
    for source in range(num_cameras):
        if not bool(camera_active[source]):
            continue
        targets = camera_active.clone()
        targets[source] = False
        values = cooccurrence[source, targets] + CAMERA_PRIOR_SMOOTHING
        prior[source, targets] = (values / values.sum()).float()
    return prior


def _fuse_prototypes(
    visual_centers: torch.Tensor,
    text_centers: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    return l2_normalize(visual_centers.float() + float(beta) * text_centers.float())


def _weighted_mean(losses: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.sum(losses.float() * weights.float()) / torch.sum(weights.float()).clamp_min(1e-12)


def _validate_statistics(
    identity_counts: torch.Tensor,
    identity_camera_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if identity_counts.dtype != torch.long or identity_counts.ndim != 1:
        raise ValueError("identity_counts must be a rank-1 torch.long tensor")
    if identity_camera_counts.dtype != torch.long or identity_camera_counts.ndim != 2:
        raise ValueError("identity_camera_counts must be a rank-2 torch.long tensor")
    if identity_camera_counts.shape[0] != identity_counts.shape[0]:
        raise ValueError("identity count tensors must share the identity dimension")
    if torch.any(identity_counts <= 0):
        raise ValueError("identity_counts must be positive")
    if torch.any(identity_camera_counts < 0):
        raise ValueError("identity_camera_counts must be non-negative")
    if not torch.equal(identity_camera_counts.sum(dim=1), identity_counts):
        raise ValueError("identity_camera_counts rows must sum to identity_counts")
    return identity_counts.detach().cpu().clone(), identity_camera_counts.detach().cpu().clone()


def _validate_shape(num_train_ids: int, num_cameras: int, feature_dim: int) -> None:
    if num_train_ids < 1 or num_cameras < 1 or feature_dim < 1:
        raise ValueError("num_train_ids, num_cameras, and feature_dim must be positive")


def _validate_momenta(head_momentum: float, tail_momentum: float) -> None:
    if not (
        math.isfinite(head_momentum)
        and math.isfinite(tail_momentum)
        and MIN_MOMENTUM <= head_momentum <= tail_momentum < MAX_MOMENTUM
    ):
        raise ValueError("TFC momentum must satisfy 0.0 <= head_momentum <= tail_momentum < 1.0")


def _validate_class_balance_beta(beta: float) -> None:
    if not math.isfinite(beta) or not 0.0 <= beta < 1.0:
        raise ValueError("TFC class-balance beta must satisfy 0.0 <= beta < 1.0")


def _validate_bool(value: Any, name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")


def _validate_camera_groups_values(camera_groups: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(camera_groups, Sequence) or isinstance(
        camera_groups, (str, bytes)
    ):
        raise ValueError("camera_groups must be a sequence of non-negative integers")
    if len(camera_groups) == 0:
        raise ValueError("camera_groups must be non-empty")
    validated: list[int] = []
    for group in camera_groups:
        if isinstance(group, bool) or not isinstance(group, int) or group < 0:
            raise ValueError("camera_groups entries must be non-negative integers")
        validated.append(int(group))
    return tuple(validated)


def _validate_camera_groups(
    camera_groups: Sequence[int] | None,
    num_cameras: int,
) -> tuple[tuple[int, ...] | None, torch.Tensor, int]:
    if camera_groups is None:
        return None, torch.arange(num_cameras, dtype=torch.long), num_cameras
    validated = _validate_camera_groups_values(camera_groups)
    if len(validated) != num_cameras:
        raise ValueError(
            f"camera_groups has {len(validated)} entries for {num_cameras} cameras"
        )
    unique_groups = sorted(set(validated))
    group_to_dense = {group: index for index, group in enumerate(unique_groups)}
    dense_ids = torch.tensor(
        [group_to_dense[group] for group in validated], dtype=torch.long
    )
    return validated, dense_ids, len(unique_groups)


def _validate_cross_camera_weighting(weighting: str) -> None:
    if weighting not in CROSS_CAMERA_WEIGHTING_MODES:
        raise ValueError(
            f"cross_camera_weighting must be one of {CROSS_CAMERA_WEIGHTING_MODES}, "
            f"got {weighting!r}"
        )


def _validate_cross_camera_hard_alpha(alpha: float) -> None:
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or alpha < 0.0
    ):
        raise ValueError("cross_camera_hard_alpha must be finite and non-negative")


def _validate_cross_modal_mode(mode: str) -> None:
    if mode not in CROSS_MODAL_MODES:
        raise ValueError(
            f"cross_modal_mode must be one of {CROSS_MODAL_MODES}, got {mode!r}"
        )


def _validate_cross_modal_temperature(temperature: float) -> None:
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise ValueError("cross_modal_temperature must be finite and positive")


def _validate_batch(
    visual_features: torch.Tensor,
    text_features: torch.Tensor,
    person_ids: torch.Tensor,
    camera_ids: torch.Tensor,
    num_train_ids: int,
    num_cameras: int,
    feature_dim: int,
) -> None:
    if visual_features.ndim != 2 or text_features.ndim != 2:
        raise ValueError("visual_features and text_features must be rank-2 tensors")
    if visual_features.shape != text_features.shape:
        raise ValueError("visual_features and text_features must have identical shapes")
    if visual_features.shape[1] != feature_dim:
        raise ValueError("TFC features do not match the center feature dimension")
    _validate_indices(person_ids, camera_ids, visual_features.shape[0], num_train_ids, num_cameras)


def _validate_loss_inputs(
    retrieval_features: torch.Tensor,
    visual_features: torch.Tensor,
    person_ids: torch.Tensor,
    camera_ids: torch.Tensor,
    num_train_ids: int,
    num_cameras: int,
    feature_dim: int,
    beta: float,
) -> None:
    if retrieval_features.ndim != 2 or visual_features.ndim != 2:
        raise ValueError("retrieval_features and visual_features must be rank-2 tensors")
    if retrieval_features.shape != visual_features.shape:
        raise ValueError("retrieval_features and visual_features must have identical shapes")
    if retrieval_features.shape[1] != feature_dim:
        raise ValueError("TFC loss features do not match the center feature dimension")
    if not math.isfinite(beta):
        raise ValueError("TFC prototype beta must be finite")
    _validate_indices(person_ids, camera_ids, retrieval_features.shape[0], num_train_ids, num_cameras)


def _validate_indices(
    person_ids: torch.Tensor,
    camera_ids: torch.Tensor,
    batch_size: int,
    num_train_ids: int,
    num_cameras: int,
) -> None:
    if person_ids.dtype != torch.long or person_ids.ndim != 1:
        raise ValueError("person_ids must be a rank-1 torch.long tensor")
    if camera_ids.dtype != torch.long or camera_ids.ndim != 1:
        raise ValueError("camera_ids must be a rank-1 torch.long tensor")
    if person_ids.shape[0] != batch_size or camera_ids.shape[0] != batch_size:
        raise ValueError("person_ids and camera_ids must match the feature batch size")
    if torch.any(person_ids < 0) or torch.any(person_ids >= num_train_ids):
        raise ValueError("person_ids contain indices outside the center bank")
    if torch.any(camera_ids < 0) or torch.any(camera_ids >= num_cameras):
        raise ValueError("camera_ids contain indices outside the center bank")
