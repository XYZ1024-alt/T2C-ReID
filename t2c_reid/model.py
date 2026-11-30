"""Injectable dual-stream T2C-ReID model wiring.

The model has three explicit forward paths:

- ``forward_stage1``: prompt alignment with identity-aware training text.
- ``forward_stage2``: ReID training. Discriminative losses act on the image
  feature (``visual_raw``) and its ``feature_head`` (BNNeck) output; the
  supervised SigLIP term scores ``visual`` against the complete precomputed
  identity-anchor matrix, so no per-sample training text is encoded here.
- ``encode_retrieval``: validation and inference retrieval with either fused
  global + camera prompts or image-only features, both routed through the
  same ``feature_head``.

``set_inference_text_cache`` installs a precomputed ``(num_cameras, dim)``
retrieval text matrix; while installed, ``encode_inference_text`` indexes it
instead of running the text tower. The caller owns the guarantee that the
camera text is constant (prompt bank and text encoder both frozen).
"""

from __future__ import annotations

from typing import Any

import torch

from t2c_reid.features import fuse_features, l2_normalize
from t2c_reid.ortho import NuisanceSubspaceProjector, OrthoProjectionOutput
from t2c_reid.prompts import PromptBank, validate_index_tensor
from t2c_reid.retrieval import FUSED_RETRIEVAL, IMAGE_ONLY_RETRIEVAL, require_retrieval_mode


class T2CReIDModel(torch.nn.Module):
    def __init__(
        self,
        image_encoder: torch.nn.Module,
        text_encoder: torch.nn.Module,
        prompt_bank: PromptBank,
        beta: float,
        feature_head: torch.nn.Module | None = None,
        nuisance_projector: NuisanceSubspaceProjector | None = None,
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.prompt_bank = prompt_bank
        self.beta = float(beta)
        self.feature_head = torch.nn.Identity() if feature_head is None else feature_head
        self.nuisance_projector = nuisance_projector
        self.ortho_strength = 1.0
        self.inference_text_cache: torch.Tensor | None = None

    def encode_retrieval(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor,
        retrieval_mode: str = FUSED_RETRIEVAL,
    ) -> torch.Tensor:
        """Inference / validation retrieval feature."""
        mode = require_retrieval_mode(retrieval_mode)
        if mode == IMAGE_ONLY_RETRIEVAL:
            _, visual_for_head, _, _ = self._encode_visual_projected(images, camera_ids)
            return l2_normalize(self.feature_head(visual_for_head))
        return self.encode_retrieval_views(images, camera_ids)[1]

    def encode_retrieval_views(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Image-only and fused retrieval features from one image forward."""
        _, visual_for_head, _, _ = self._encode_visual_projected(images, camera_ids)
        bn_features = self.feature_head(visual_for_head)
        text = self.encode_inference_text(camera_ids)
        return l2_normalize(bn_features), fuse_features(bn_features, text, self.beta)

    def encode_visual_raw(self, images: torch.Tensor, camera_ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.image_encoder(images, camera_ids=camera_ids)

    def encode_visual_with_parts(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Encode raw image features and any optional part-pooled features."""
        forward_with_parts = getattr(self.image_encoder, "forward_with_parts", None)
        if (
            callable(forward_with_parts)
            and getattr(self.image_encoder, "num_parts", None) != 0
        ):
            visual_raw, part_feats = forward_with_parts(images, camera_ids=camera_ids)
            return visual_raw, tuple(part_feats)
        return self.encode_visual_raw(images, camera_ids), ()

    def _encode_visual_projected(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
        *,
        with_parts: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, ...],
        OrthoProjectionOutput | None,
    ]:
        if self.nuisance_projector is None:
            if with_parts:
                visual_raw, part_feats = self.encode_visual_with_parts(images, camera_ids)
                return visual_raw, visual_raw, part_feats, None
            visual_raw = self.encode_visual_raw(images, camera_ids)
            return visual_raw, visual_raw, (), None

        if self.nuisance_projector.basis_maker is None:
            if with_parts:
                visual_raw, part_feats = self.encode_visual_with_parts(images, camera_ids)
            else:
                visual_raw, part_feats = self.encode_visual_raw(images, camera_ids), ()
            patch_tokens: torch.Tensor | None = None
        else:
            forward_with_tokens = getattr(self.image_encoder, "forward_with_tokens", None)
            if not callable(forward_with_tokens):
                raise TypeError(
                    "adaptive nuisance_projector requires image_encoder.forward_with_tokens"
                )
            visual_raw, part_feats, patch_tokens = forward_with_tokens(
                images, camera_ids=camera_ids
            )
            part_feats = tuple(part_feats) if with_parts else ()

        projection = self.nuisance_projector(
            visual_raw,
            patch_tokens,
            strength=self.ortho_strength,
        )
        return visual_raw, projection.visual_ortho, part_feats, projection

    def encode_visual(self, images: torch.Tensor, camera_ids: torch.Tensor | None = None) -> torch.Tensor:
        return l2_normalize(self.encode_visual_raw(images, camera_ids))

    def encode_inference_text(self, camera_ids: torch.Tensor) -> torch.Tensor:
        if self.inference_text_cache is not None:
            validate_index_tensor(camera_ids, self.inference_text_cache.shape[0], "camera_ids")
            return self.inference_text_cache[camera_ids]
        prompts = self.prompt_bank.inference_prompts(camera_ids)
        return self.project_nuisance_text(self.encode_text(prompts))

    def project_nuisance_text(self, text_features: torch.Tensor) -> torch.Tensor:
        """Apply global nuisance projection to text when enabled."""
        if (
            self.nuisance_projector is not None
            and self.nuisance_projector.project_text_enabled
        ):
            return self.nuisance_projector.project_text(
                text_features, strength=self.ortho_strength
            )
        return text_features

    def set_inference_text_cache(self, cache: torch.Tensor | None) -> None:
        """Install (or clear with ``None``) the precomputed per-camera retrieval text.

        Only valid while the camera text is provably constant — the prompt
        bank and the text encoder must both be frozen; the caller owns that
        guarantee.
        """
        if cache is not None:
            if cache.ndim != 2:
                raise ValueError("inference text cache must be a rank-2 (num_cameras, dim) tensor")
            if cache.shape[0] != self.prompt_bank.camera_prompts.shape[0]:
                raise ValueError("inference text cache must have exactly one row per camera prompt")
        self.inference_text_cache = cache

    def encode_training_text(self, camera_ids: torch.Tensor, person_ids: torch.Tensor) -> torch.Tensor:
        prompts = self.prompt_bank.training_prompts(camera_ids, person_ids)
        return self.encode_text(prompts)

    def forward_stage1(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor,
        person_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Stage-1 prompt alignment forward (bypasses nuisance projection)."""
        visual = self.encode_visual(images, camera_ids)
        text = self.encode_training_text(camera_ids, person_ids)
        return {"visual": visual, "text": text}

    def forward_stage2(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor,
        person_ids: torch.Tensor,
    ) -> dict[str, Any]:
        """Stage-2 ReID training forward.

        ``person_ids`` no longer selects per-sample training text: the Stage-2
        supervised SigLIP loss scores ``visual`` against the complete
        precomputed identity-anchor matrix. The parameter is kept so both stage
        forwards share one signature.

        ``bn`` is the feature-head output; with the default ``linear`` head
        (Identity) it equals ``visual_raw`` (or ``visual_ortho`` when orthogonal
        nuisance projection is active) bitwise and no batch norm ran.
        When the image encoder exposes non-empty part features (e.g.
        ``vision_pool_mode="part_map"``), ``"part_feats"`` holds the tuple of
        per-stripe ``[B, D]`` tensors for training-only auxiliary supervision.
        """
        _ = person_ids
        visual_raw, visual_for_head, part_feats, projection = (
            self._encode_visual_projected(images, camera_ids, with_parts=True)
        )
        bn_features = self.feature_head(visual_for_head)
        retrieval_text = self.encode_inference_text(camera_ids)
        retrieval = fuse_features(bn_features, retrieval_text, self.beta)
        outputs: dict[str, Any] = {
            "visual_raw": visual_raw,
            "bn": bn_features,
            "visual": l2_normalize(visual_raw),
            "retrieval": retrieval,
        }
        if part_feats:
            outputs["part_feats"] = part_feats
        if projection is not None:
            outputs["visual_ortho"] = projection.visual_ortho
            outputs["ortho_basis_u"] = projection.basis_u
            outputs["ortho_nuisance_energy"] = projection.nuisance_energy
        return outputs

    def encode_text(self, prompts: torch.Tensor) -> torch.Tensor:
        """Encode prompt embeddings through the configured text encoder."""
        text_features = self.text_encoder(prompts)
        return l2_normalize(text_features)
