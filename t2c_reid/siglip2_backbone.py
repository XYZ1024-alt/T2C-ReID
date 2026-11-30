"""Transformers adapters for the fixed and patchified SigLIP 2 formats.

Hugging Face publishes ``google/siglip2-so400m-patch14-384`` as a fixed
``SiglipModel`` that consumes BCHW images. Native ``Siglip2Model`` checkpoints
consume patch vectors plus a patch mask and spatial shape. The image adapter
keeps the ReID boundary on BCHW tensors and dispatches to the loaded model's
actual format.

The text adapter injects learnable prompts into token-embedding space and
preserves the loaded checkpoint's fixed-length padding and final-position
pooling semantics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any

import torch
import torch.nn.functional as F
from transformers.masking_utils import create_bidirectional_mask

from t2c_reid.prompts import validate_index_tensor


SIGLIP2_MODEL_ID = "google/siglip2-so400m-patch14-384"
VISION_POOL_MAP = "map"
VISION_POOL_PART_MAP = "part_map"
VISION_POOL_MODES = (VISION_POOL_MAP, VISION_POOL_PART_MAP)
DEFAULT_VISION_PART_SPLITS: tuple[float, ...] = (0.25, 0.60)


@dataclass(frozen=True)
class Siglip2VisionInputs:
    pixel_values: torch.Tensor
    pixel_attention_mask: torch.Tensor
    spatial_shapes: torch.Tensor


class TransformersSiglip2ImageEncoder(torch.nn.Module):
    """SigLIP 2 image encoder with optional SIE, multi-layer fusion, and part-probed MAP."""

    def __init__(
        self,
        siglip2_model: torch.nn.Module,
        num_cameras: int | None = None,
        sie_coe: float = 0.0,
        vision_pool_mode: str = VISION_POOL_MAP,
        vision_part_splits: Sequence[float] = DEFAULT_VISION_PART_SPLITS,
        vision_multilayer_indices: Sequence[int] = (),
    ):
        super().__init__()
        self.siglip2_model = siglip2_model
        self.patch_size = siglip2_patch_size(siglip2_model)
        self.max_num_patches = siglip2_max_num_patches(siglip2_model)
        self.uses_patchified_inputs = siglip2_uses_patchified_inputs(siglip2_model)
        self.vision_pool_mode = _validate_vision_pool_mode(vision_pool_mode)
        self.vision_part_splits = _validate_vision_part_splits(vision_part_splits)
        self.vision_multilayer_indices = _normalize_multilayer_indices(
            siglip2_model.vision_model,
            vision_multilayer_indices,
        )
        self._multilayer_index_set = frozenset(self.vision_multilayer_indices)
        self.num_parts = (
            len(self.vision_part_splits) + 1
            if self.vision_pool_mode == VISION_POOL_PART_MAP
            else 0
        )

        hidden_dim = siglip2_vision_hidden_dim(siglip2_model)
        self.sie_coe = float(sie_coe)
        self.sie_embedding: torch.nn.Embedding | None = None
        if self.sie_coe != 0.0 and num_cameras is not None:
            _require_positive(num_cameras, "num_cameras")
            self.sie_embedding = torch.nn.Embedding(num_cameras, hidden_dim)
            torch.nn.init.trunc_normal_(self.sie_embedding.weight, std=SIE_INIT_STD)

        self.multilayer_norms: torch.nn.ModuleList | None = None
        self.layer_gates: torch.nn.Parameter | None = None
        if self.vision_multilayer_indices:
            vision_model = siglip2_model.vision_model
            post_ln = getattr(vision_model, "post_layernorm", None)
            eps = float(getattr(post_ln, "eps", getattr(vision_model.config, "layer_norm_eps", 1e-6)))
            ref_param = next(vision_model.parameters(), None)
            device = ref_param.device if ref_param is not None else None
            dtype = ref_param.dtype if ref_param is not None else None
            self.multilayer_norms = torch.nn.ModuleList(
                [
                    torch.nn.LayerNorm(hidden_dim, eps=eps, device=device, dtype=dtype)
                    for _ in self.vision_multilayer_indices
                ]
            )
            self.layer_gates = torch.nn.Parameter(
                torch.zeros(len(self.vision_multilayer_indices), device=device, dtype=dtype)
            )

        self.part_probes: torch.nn.Parameter | None = None
        self.part_gates: torch.nn.Parameter | None = None
        if self.vision_pool_mode == VISION_POOL_PART_MAP:
            probe = _validated_pooling_head_probe(siglip2_model.vision_model, hidden_dim)
            self.part_probes = torch.nn.Parameter(
                probe.detach().clone().repeat(self.num_parts, 1, 1)
            )
            self.part_gates = torch.nn.Parameter(
                torch.zeros(self.num_parts, dtype=probe.dtype, device=probe.device)
            )

    def extra_pooling_parameter_names(self) -> frozenset[str]:
        """Return local parameter names added by part pooling or multi-layer fusion."""
        names: list[str] = []
        if self.part_probes is not None:
            names.append("part_probes")
        if self.part_gates is not None:
            names.append("part_gates")
        if self.layer_gates is not None:
            names.append("layer_gates")
        if self.multilayer_norms is not None:
            for name, _ in self.multilayer_norms.named_parameters():
                names.append(f"multilayer_norms.{name}")
        return frozenset(names)

    def extra_pooling_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        """Return parameters added by part pooling or multi-layer fusion."""
        names = self.extra_pooling_parameter_names()
        if not names:
            return ()
        return tuple(
            parameter
            for name, parameter in self.named_parameters()
            if name in names
        )

    def forward(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_parts(images, camera_ids=camera_ids)[0]

    def forward_with_parts(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Encode images, returning ``(visual_raw, part_feats)``.

        In ``"map"`` mode ``part_feats`` is an empty tuple. In ``"part_map"``
        mode ``part_feats`` contains ``K = len(vision_part_splits) + 1``
        stripe features pooled through the shared attention pooling head.
        """
        visual_raw, part_feats, _ = self._encode_vision_outputs(
            images, camera_ids=camera_ids, return_tokens=False
        )
        return visual_raw, part_feats

    def forward_with_tokens(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
        """Encode images, returning ``(visual_raw, part_feats, last_hidden_state)``."""
        visual_raw, part_feats, last_hidden_state = self._encode_vision_outputs(
            images, camera_ids=camera_ids, return_tokens=True
        )
        if last_hidden_state is None:
            raise RuntimeError("vision encoder did not return last_hidden_state")
        return visual_raw, part_feats, last_hidden_state

    def _encode_vision_outputs(
        self,
        images: torch.Tensor,
        *,
        camera_ids: torch.Tensor | None = None,
        return_tokens: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor | None]:
        if self.uses_patchified_inputs:
            patchified_inputs = patchify_siglip2_images(
                images,
                patch_size=self.patch_size,
                max_num_patches=self.max_num_patches,
            )
            patches_height = int(patchified_inputs.spatial_shapes[0, 0].item())
            patches_width = int(patchified_inputs.spatial_shapes[0, 1].item())
        else:
            patchified_inputs = None
            _, _, patches_height, patches_width, _ = _validate_image_tensor_size(
                images,
                patch_size=self.patch_size,
                max_num_patches=self.max_num_patches,
                require_divisible=False,
            )

        stripe_bounds = (
            _part_stripe_bounds(patches_height, self.vision_part_splits)
            if self.vision_pool_mode == VISION_POOL_PART_MAP
            else None
        )

        if self.sie_embedding is not None:
            if camera_ids is None:
                raise ValueError(
                    "camera_ids is required when the SIE camera embedding is enabled"
                )
            validate_index_tensor(
                camera_ids, self.sie_embedding.num_embeddings, "camera_ids"
            )

        # Preserve the exact official vision_model fast path when neither SIE nor
        # multi-layer fusion needs custom encoder execution.
        if self.sie_embedding is None and not self.vision_multilayer_indices:
            if patchified_inputs is not None:
                output = self.siglip2_model.vision_model(
                    pixel_values=patchified_inputs.pixel_values,
                    pixel_attention_mask=patchified_inputs.pixel_attention_mask,
                    spatial_shapes=patchified_inputs.spatial_shapes,
                )
                global_feature = _pooler_output(output, "SigLIP 2 vision model")
                pixel_attention_mask: torch.Tensor | None = (
                    patchified_inputs.pixel_attention_mask
                )
            else:
                output = self.siglip2_model.vision_model(
                    pixel_values=images,
                    interpolate_pos_encoding=True,
                )
                global_feature = _pooler_output(output, "SigLIP 2 fixed vision model")
                pixel_attention_mask = None

            if stripe_bounds is None and not return_tokens:
                return global_feature, (), None
            last_hidden_state = _last_hidden_state(output)
            if stripe_bounds is None:
                return global_feature, (), last_hidden_state
            visual_raw, part_feats = self._pool_and_fuse_parts(
                global_feature,
                last_hidden_state,
                patches_height=patches_height,
                patches_width=patches_width,
                stripe_bounds=stripe_bounds,
                pixel_attention_mask=pixel_attention_mask,
            )
            return visual_raw, part_feats, (last_hidden_state if return_tokens else None)

        if patchified_inputs is not None:
            last_hidden_state, pixel_attention_mask = self._encode_patchified_tokens(
                patchified_inputs, camera_ids
            )
        else:
            last_hidden_state = self._encode_fixed_tokens(images, camera_ids)
            pixel_attention_mask = None

        vision_model = self.siglip2_model.vision_model
        if not getattr(vision_model, "use_head", False):
            raise ValueError(
                "SigLIP 2 vision model must expose its attention pooling head"
            )
        global_feature = (
            vision_model.head(last_hidden_state, pixel_attention_mask)
            if self.uses_patchified_inputs
            else vision_model.head(last_hidden_state)
        )
        if stripe_bounds is None:
            return global_feature, (), (last_hidden_state if return_tokens else None)
        visual_raw, part_feats = self._pool_and_fuse_parts(
            global_feature,
            last_hidden_state,
            patches_height=patches_height,
            patches_width=patches_width,
            stripe_bounds=stripe_bounds,
            pixel_attention_mask=pixel_attention_mask,
        )
        return visual_raw, part_feats, (last_hidden_state if return_tokens else None)

    def _encode_patchified_tokens(
        self,
        inputs: Siglip2VisionInputs,
        camera_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vision_model = self.siglip2_model.vision_model
        hidden_states = vision_model.embeddings(
            inputs.pixel_values,
            inputs.spatial_shapes,
        )
        if self.sie_embedding is not None:
            if camera_ids is None:
                raise ValueError(
                    "camera_ids is required when the SIE camera embedding is enabled"
                )
            hidden_states = (
                hidden_states + self.sie_coe * self.sie_embedding(camera_ids).unsqueeze(1)
            )
        attention_mask = create_bidirectional_mask(
            config=vision_model.config,
            inputs_embeds=hidden_states,
            attention_mask=inputs.pixel_attention_mask,
        )
        last_hidden_state = self._run_vision_encoder_and_norm(
            vision_model,
            hidden_states,
            attention_mask=attention_mask,
        )
        return last_hidden_state, inputs.pixel_attention_mask

    def _encode_fixed_tokens(
        self,
        images: torch.Tensor,
        camera_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        vision_model = self.siglip2_model.vision_model
        hidden_states = vision_model.embeddings(
            images,
            interpolate_pos_encoding=True,
        )
        if self.sie_embedding is not None:
            if camera_ids is None:
                raise ValueError(
                    "camera_ids is required when the SIE camera embedding is enabled"
                )
            hidden_states = (
                hidden_states + self.sie_coe * self.sie_embedding(camera_ids).unsqueeze(1)
            )
        return self._run_vision_encoder_and_norm(
            vision_model,
            hidden_states,
            attention_mask=None,
        )

    def _run_vision_encoder_and_norm(
        self,
        vision_model: torch.nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.vision_multilayer_indices:
            if attention_mask is None:
                encoder_outputs = vision_model.encoder(inputs_embeds=hidden_states)
            else:
                encoder_outputs = vision_model.encoder(
                    inputs_embeds=hidden_states,
                    attention_mask=attention_mask,
                )
            return vision_model.post_layernorm(_last_hidden_state(encoder_outputs))

        captured: dict[int, torch.Tensor] = {}
        for layer_index, encoder_layer in enumerate(vision_model.encoder.layers):
            hidden_states = encoder_layer(hidden_states, attention_mask)
            if layer_index in self._multilayer_index_set:
                captured[layer_index] = hidden_states
        last_hidden_state = vision_model.post_layernorm(hidden_states)
        return self._fuse_multilayer_states(last_hidden_state, captured)

    def _fuse_multilayer_states(
        self,
        last_hidden_state: torch.Tensor,
        captured: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        if self.multilayer_norms is None or self.layer_gates is None:
            raise ValueError("multi-layer fusion parameters are not initialized")
        fused = last_hidden_state
        for gate_index, layer_index in enumerate(self.vision_multilayer_indices):
            normed = self.multilayer_norms[gate_index](captured[layer_index])
            gate = torch.tanh(self.layer_gates[gate_index]).to(dtype=fused.dtype)
            fused = fused + gate * normed.to(dtype=fused.dtype)
        return fused

    def _pool_and_fuse_parts(
        self,
        global_feature: torch.Tensor,
        last_hidden_state: torch.Tensor,
        *,
        patches_height: int,
        patches_width: int,
        stripe_bounds: tuple[tuple[int, int], ...],
        pixel_attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if self.part_probes is None or self.part_gates is None:
            raise ValueError("part_map pooling parameters are not initialized")
        batch_size, num_tokens, hidden_dim = last_hidden_state.shape
        expected_tokens = patches_height * patches_width
        if num_tokens != expected_tokens:
            raise ValueError(
                f"vision token count {num_tokens} does not match spatial patch grid "
                f"{patches_height}x{patches_width} ({expected_tokens})"
            )
        head = self.siglip2_model.vision_model.head
        grid = last_hidden_state.reshape(
            batch_size, patches_height, patches_width, hidden_dim
        )
        mask_grid = (
            pixel_attention_mask.reshape(batch_size, patches_height, patches_width)
            if pixel_attention_mask is not None
            else None
        )
        part_feats: list[torch.Tensor] = []
        visual_raw = global_feature
        for part_index, (start_row, end_row) in enumerate(stripe_bounds):
            stripe_tokens = grid[:, start_row:end_row, :, :].reshape(
                batch_size, (end_row - start_row) * patches_width, hidden_dim
            )
            stripe_mask = (
                mask_grid[:, start_row:end_row, :].reshape(
                    batch_size, (end_row - start_row) * patches_width
                )
                if mask_grid is not None
                else None
            )
            part_feat = _run_attention_pooling_head(
                head,
                self.part_probes[part_index : part_index + 1],
                stripe_tokens,
                attention_mask=stripe_mask,
            )
            part_feats.append(part_feat)
            gate = torch.tanh(self.part_gates[part_index]).to(dtype=visual_raw.dtype)
            visual_raw = visual_raw + gate * part_feat.to(dtype=visual_raw.dtype)
        return visual_raw, tuple(part_feats)


class TransformersSiglip2TextEncoder(torch.nn.Module):
    """SigLIP 2 text encoder with fixed-length learnable prompt injection."""

    def __init__(
        self,
        siglip2_model: torch.nn.Module,
        context_length: int,
        bos_token_id: int,
        eos_token_id: int,
        pad_token_id: int,
        trainable_embeddings: bool = True,
        prefix_token_ids: tuple[int, ...] = (),
        suffix_token_ids: tuple[int, ...] = (),
        left_padding: bool = True,
        include_bos_token: bool = True,
        mask_padding: bool = True,
    ):
        super().__init__()
        _require_positive(context_length, "context_length")
        self.siglip2_model = siglip2_model
        self.context_length = context_length
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(pad_token_id)
        self.prefix_token_ids = tuple(int(token_id) for token_id in prefix_token_ids)
        self.suffix_token_ids = tuple(int(token_id) for token_id in suffix_token_ids)
        self.left_padding = bool(left_padding)
        self.include_bos_token = bool(include_bos_token)
        self.mask_padding = bool(mask_padding)
        self.max_length = int(
            siglip2_model.text_model.embeddings.position_embedding.weight.shape[0]
        )
        content_length = (
            1
            + int(self.include_bos_token)
            + len(self.prefix_token_ids)
            + context_length
            + len(self.suffix_token_ids)
        )
        if content_length > self.max_length:
            raise ValueError(
                f"prompt content length {content_length} (special tokens + template + "
                f"{context_length} slots) exceeds the SigLIP 2 text length "
                f"({self.max_length})"
            )
        self.padding_length = self.max_length - content_length
        self._freeze_unfreeze(trainable_embeddings)

    def forward(self, prompt_embeddings: torch.Tensor) -> torch.Tensor:
        if prompt_embeddings.ndim != 3:
            raise ValueError(
                "prompt_embeddings must have shape [batch, context_length, hidden_dim]"
            )
        batch_size, context_length, hidden_dim = prompt_embeddings.shape
        if context_length != self.context_length:
            raise ValueError(
                f"prompt_embeddings context length {context_length} does not match "
                f"encoder context_length {self.context_length}"
            )
        expected_hidden_dim = self.embedding_dim()
        if hidden_dim != expected_hidden_dim:
            raise ValueError(
                f"prompt_embeddings hidden dim {hidden_dim} does not match SigLIP 2 "
                f"text hidden dim {expected_hidden_dim}"
            )
        hidden_states, attention_mask = self._build_hidden_states(
            prompt_embeddings, batch_size
        )
        encoded = self._run_text_transformer(hidden_states, attention_mask)
        projected = self.siglip2_model.text_model.head(encoded[:, -1, :])
        return F.normalize(projected, p=2.0, dim=-1, eps=DEFAULT_EPS)

    def embedding_dim(self) -> int:
        return int(
            self.siglip2_model.text_model.embeddings.token_embedding.weight.shape[1]
        )

    def encode_token_ids(
        self,
        token_id_sequences: Sequence[Sequence[int]],
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Encode plain token-ID sequences using the checkpoint's native padding layout."""
        sequences = tuple(tuple(int(token_id) for token_id in seq) for seq in token_id_sequences)
        if not sequences:
            raise ValueError("token_id_sequences must contain at least one sequence")
        embeddings = self.siglip2_model.text_model.embeddings
        vocab_size = int(embeddings.token_embedding.weight.shape[0])
        target_device = (
            embeddings.token_embedding.weight.device
            if device is None
            else torch.device(device)
        )
        rows: list[list[int]] = []
        mask_rows: list[list[int]] = []
        for index, seq in enumerate(sequences):
            if not seq:
                raise ValueError(f"token_id_sequences[{index}] must not be empty")
            content = [
                *((self.bos_token_id,) if self.include_bos_token else ()),
                *seq,
                self.eos_token_id,
            ]
            if len(content) > self.max_length:
                raise ValueError(
                    f"token sequence {index} length {len(content)} (with special tokens) "
                    f"exceeds SigLIP 2 text length ({self.max_length})"
                )
            for token_id in content:
                if token_id < 0 or token_id >= vocab_size:
                    raise ValueError(
                        f"token_id {token_id} in sequence {index} is outside [0, {vocab_size})"
                    )
            pad_len = self.max_length - len(content)
            pad_ids = [self.pad_token_id] * pad_len
            if self.left_padding:
                rows.append([*pad_ids, *content])
                mask_rows.append([0] * pad_len + [1] * len(content))
            else:
                rows.append([*content, *pad_ids])
                mask_rows.append([1] * len(content) + [0] * pad_len)

        batch_size = len(rows)
        input_ids = torch.tensor(rows, dtype=torch.long, device=target_device)
        token_embeds = embeddings.token_embedding(input_ids)
        position_ids = torch.arange(self.max_length, device=target_device).unsqueeze(0)
        position_ids = position_ids.expand(batch_size, self.max_length)
        hidden_states = embeddings(inputs_embeds=token_embeds, position_ids=position_ids)
        attention_mask = (
            torch.tensor(mask_rows, dtype=torch.long, device=target_device)
            if self.mask_padding
            else None
        )
        encoded = self._run_text_transformer(hidden_states, attention_mask)
        projected = self.siglip2_model.text_model.head(encoded[:, -1, :])
        return F.normalize(projected, p=2.0, dim=-1, eps=DEFAULT_EPS)

    def _build_hidden_states(
        self,
        prompt_embeddings: torch.Tensor,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        device = prompt_embeddings.device
        content_ids = (
            *((self.bos_token_id,) if self.include_bos_token else ()),
            *self.prefix_token_ids,
            *((self.pad_token_id,) * self.context_length),
            *self.suffix_token_ids,
            self.eos_token_id,
        )
        padding_ids = (self.pad_token_id,) * self.padding_length
        if self.left_padding:
            template_ids = (*padding_ids, *content_ids)
            prompt_start = (
                self.padding_length
                + int(self.include_bos_token)
                + len(self.prefix_token_ids)
            )
        else:
            template_ids = (*content_ids, *padding_ids)
            prompt_start = int(self.include_bos_token) + len(self.prefix_token_ids)
        template = torch.tensor(template_ids, dtype=torch.long, device=device)
        template = template.unsqueeze(0).expand(batch_size, self.max_length)
        embeddings = self.siglip2_model.text_model.embeddings
        token_embeds = embeddings.token_embedding(template).clone()
        prompt_block = slice(prompt_start, prompt_start + self.context_length)
        token_embeds[:, prompt_block, :] = prompt_embeddings
        position_ids = torch.arange(self.max_length, device=device).unsqueeze(0)
        position_ids = position_ids.expand(batch_size, self.max_length)
        hidden_states = embeddings(inputs_embeds=token_embeds, position_ids=position_ids)
        if not self.mask_padding:
            return hidden_states, None
        attention_mask = torch.ones(
            (batch_size, self.max_length), dtype=torch.long, device=device
        )
        if self.padding_length:
            if self.left_padding:
                attention_mask[:, : self.padding_length] = 0
            else:
                attention_mask[:, -self.padding_length :] = 0
        return hidden_states, attention_mask

    def _run_text_transformer(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        text_model = self.siglip2_model.text_model
        encoder_attention_mask = create_bidirectional_mask(
            config=text_model.config,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
        )
        encoder_outputs = text_model.encoder(
            inputs_embeds=hidden_states,
            attention_mask=encoder_attention_mask,
        )
        return text_model.final_layer_norm(_last_hidden_state(encoder_outputs))

    def _freeze_unfreeze(self, trainable: bool) -> None:
        for parameter in self.siglip2_model.text_model.parameters():
            parameter.requires_grad_(trainable)


def _validate_image_tensor_size(
    images: torch.Tensor,
    *,
    patch_size: int,
    max_num_patches: int,
    require_divisible: bool = True,
) -> tuple[int, int, int, int, int]:
    if images.ndim != 4:
        raise ValueError("images must have shape [batch, channels, height, width]")
    _require_positive(patch_size, "patch_size")
    _require_positive(max_num_patches, "max_num_patches")
    batch_size, channels, height, width = images.shape
    if batch_size < 1 or channels < 1:
        raise ValueError("images must contain at least one image and one channel")
    if height < patch_size or width < patch_size:
        raise ValueError(
            f"image size {height}x{width} must contain at least one "
            f"{patch_size}x{patch_size} patch"
        )
    if require_divisible and (
        height % patch_size != 0 or width % patch_size != 0
    ):
        raise ValueError(
            f"image size {height}x{width} must be divisible by SigLIP 2 patch size "
            f"{patch_size}"
        )
    patches_height = height // patch_size
    patches_width = width // patch_size
    patch_count = patches_height * patches_width
    if patch_count > max_num_patches:
        raise ValueError(
            f"image size {height}x{width} produces {patch_count} patches, exceeding "
            f"the SigLIP 2 budget of {max_num_patches}"
        )
    return batch_size, channels, patches_height, patches_width, patch_count


def patchify_siglip2_images(
    images: torch.Tensor,
    *,
    patch_size: int,
    max_num_patches: int,
) -> Siglip2VisionInputs:
    """Patchify normalized BCHW images in the H-W-C ordering used by SigLIP 2."""

    batch_size, channels, patches_height, patches_width, patch_count = (
        _validate_image_tensor_size(
            images,
            patch_size=patch_size,
            max_num_patches=max_num_patches,
        )
    )
    patches = images.unfold(2, patch_size, patch_size).unfold(
        3, patch_size, patch_size
    )
    patches = patches.permute(0, 2, 3, 4, 5, 1).contiguous()
    pixel_values = patches.view(
        batch_size, patch_count, patch_size * patch_size * channels
    )
    pixel_attention_mask = torch.ones(
        (batch_size, patch_count), dtype=torch.long, device=images.device
    )
    spatial_shapes = torch.tensor(
        (patches_height, patches_width), dtype=torch.long, device=images.device
    )
    spatial_shapes = spatial_shapes.unsqueeze(0).expand(batch_size, 2).clone()
    return Siglip2VisionInputs(pixel_values, pixel_attention_mask, spatial_shapes)


def validate_siglip2_image_size(
    image_size: tuple[int, int],
    siglip2_model: Any,
) -> int:
    if len(image_size) != 2:
        raise ValueError("image_size must be a (height, width) pair")
    height, width = (int(image_size[0]), int(image_size[1]))
    _require_positive(height, "image_height")
    _require_positive(width, "image_width")
    patch_size = siglip2_patch_size(siglip2_model)
    if height < patch_size or width < patch_size:
        raise ValueError(
            f"image size {height}x{width} must contain at least one "
            f"{patch_size}x{patch_size} patch"
        )
    if siglip2_uses_patchified_inputs(siglip2_model) and (
        height % patch_size != 0 or width % patch_size != 0
    ):
        raise ValueError(
            f"image size {height}x{width} must be divisible by SigLIP 2 patch size "
            f"{patch_size}"
        )
    patch_count = (height // patch_size) * (width // patch_size)
    max_num_patches = siglip2_max_num_patches(siglip2_model)
    if patch_count > max_num_patches:
        raise ValueError(
            f"image size {height}x{width} produces {patch_count} patches, exceeding "
            f"the SigLIP 2 budget of {max_num_patches}"
        )
    return patch_count


def siglip2_feature_dim(siglip2_model: Any) -> int:
    text_projection = getattr(
        getattr(getattr(siglip2_model, "config", None), "text_config", None),
        "projection_size",
        None,
    )
    vision_hidden = getattr(
        getattr(getattr(siglip2_model, "config", None), "vision_config", None),
        "hidden_size",
        None,
    )
    if not isinstance(text_projection, int):
        raise ValueError("SigLIP 2 config must expose integer text_config.projection_size")
    if not isinstance(vision_hidden, int):
        raise ValueError("SigLIP 2 config must expose integer vision_config.hidden_size")
    _require_positive(text_projection, "text_projection_size")
    _require_positive(vision_hidden, "vision_hidden_dim")
    if text_projection != vision_hidden:
        raise ValueError(
            "SigLIP 2 text projection size and vision feature size must match "
            f"({text_projection} != {vision_hidden})"
        )
    return text_projection


def siglip2_vision_hidden_dim(siglip2_model: Any) -> int:
    hidden = getattr(
        getattr(getattr(siglip2_model, "config", None), "vision_config", None),
        "hidden_size",
        None,
    )
    if not isinstance(hidden, int):
        raise ValueError("SigLIP 2 config must expose integer vision_config.hidden_size")
    _require_positive(hidden, "vision_hidden_dim")
    return hidden


def siglip2_text_hidden_dim(siglip2_model: Any) -> int:
    embedding = getattr(
        getattr(getattr(siglip2_model, "text_model", None), "embeddings", None),
        "token_embedding",
        None,
    )
    weight = getattr(embedding, "weight", None) if embedding is not None else None
    if weight is None or weight.ndim != 2:
        raise ValueError(
            "SigLIP 2 model must expose text_model.embeddings.token_embedding "
            "with weight [vocab, hidden]"
        )
    hidden = int(weight.shape[1])
    _require_positive(hidden, "text_hidden_dim")
    return hidden


def siglip2_patch_size(siglip2_model: Any) -> int:
    patch_size = getattr(
        getattr(getattr(siglip2_model, "config", None), "vision_config", None),
        "patch_size",
        None,
    )
    if isinstance(patch_size, (tuple, list)):
        if len(patch_size) != 2 or int(patch_size[0]) != int(patch_size[1]):
            raise ValueError("SigLIP 2 requires a square vision patch size")
        patch_size = int(patch_size[0])
    if not isinstance(patch_size, int):
        raise ValueError("SigLIP 2 config must expose integer vision_config.patch_size")
    _require_positive(patch_size, "patch_size")
    return patch_size


def siglip2_uses_patchified_inputs(siglip2_model: Any) -> bool:
    patch_embedding = getattr(
        getattr(getattr(siglip2_model, "vision_model", None), "embeddings", None),
        "patch_embedding",
        None,
    )
    weight = getattr(patch_embedding, "weight", None)
    if weight is None:
        raise ValueError("SigLIP 2 vision model must expose patch_embedding.weight")
    if weight.ndim == 2:
        return True
    if weight.ndim == 4:
        return False
    raise ValueError(
        f"unsupported SigLIP 2 patch embedding rank: {weight.ndim}"
    )


def siglip2_max_num_patches(siglip2_model: Any) -> int:
    vision_config = getattr(
        getattr(siglip2_model, "config", None), "vision_config", None
    )
    configured = getattr(vision_config, "num_patches", None)
    position_embedding = getattr(
        getattr(getattr(siglip2_model, "vision_model", None), "embeddings", None),
        "position_embedding",
        None,
    )
    position_weight = getattr(position_embedding, "weight", None)
    if position_weight is None or position_weight.ndim != 2:
        raise ValueError("SigLIP 2 vision model must expose positional embeddings")
    position_count = int(position_weight.shape[0])
    if isinstance(configured, int):
        num_patches = configured
    else:
        image_size = getattr(vision_config, "image_size", None)
        patch_size = siglip2_patch_size(siglip2_model)
        if not isinstance(image_size, int):
            raise ValueError(
                "fixed SigLIP 2 config must expose integer vision_config.image_size"
            )
        num_patches = (image_size // patch_size) ** 2
    _require_positive(num_patches, "num_patches")
    if position_count != num_patches:
        raise ValueError(
            "SigLIP 2 positional embedding count disagrees with the derived patch budget "
            f"({position_count} != {num_patches})"
        )
    side = math.isqrt(num_patches)
    if side * side != num_patches:
        raise ValueError(
            "SigLIP 2 patch budget must be a perfect square for positional "
            "embedding interpolation"
        )
    return num_patches


def _validate_vision_pool_mode(mode: str) -> str:
    if not isinstance(mode, str) or mode not in VISION_POOL_MODES:
        raise ValueError(
            f"unsupported vision_pool_mode {mode!r}; expected one of {VISION_POOL_MODES}"
        )
    return mode


def _validate_vision_part_splits(splits: Sequence[float]) -> tuple[float, ...]:
    if isinstance(splits, (str, bytes)):
        raise ValueError("vision_part_splits must be a sequence of floats in (0, 1)")
    values = tuple(splits)
    if not values:
        raise ValueError("vision_part_splits must contain at least one split")
    validated: list[float] = []
    previous = 0.0
    for split in values:
        if isinstance(split, bool) or not isinstance(split, Real):
            raise ValueError(
                f"vision_part_splits entries must be floats, got {split!r}"
            )
        value = float(split)
        if not math.isfinite(value) or not (0.0 < value < 1.0):
            raise ValueError(
                f"vision_part_splits entries must lie strictly inside (0, 1), got {split!r}"
            )
        if value <= previous:
            raise ValueError(
                f"vision_part_splits must be strictly increasing, got {values!r}"
            )
        validated.append(value)
        previous = value
    return tuple(validated)


def _normalize_multilayer_indices(
    vision_model: torch.nn.Module,
    indices: Sequence[int],
) -> tuple[int, ...]:
    if isinstance(indices, (str, bytes)):
        raise ValueError("vision_multilayer_indices must be a sequence of integers")
    raw_indices = tuple(indices)
    if not raw_indices:
        return ()
    layers = getattr(getattr(vision_model, "encoder", None), "layers", None)
    if not isinstance(layers, torch.nn.ModuleList) or len(layers) < 1:
        raise ValueError(
            "vision_multilayer_indices requires vision_model.encoder.layers"
        )
    num_layers = len(layers)
    normalized: list[int] = []
    seen: set[int] = set()
    for raw_index in raw_indices:
        if isinstance(raw_index, bool) or not isinstance(raw_index, Integral):
            raise ValueError(
                f"vision_multilayer_indices entries must be integers, got {raw_index!r}"
            )
        index = int(raw_index)
        resolved = index + num_layers if index < 0 else index
        if resolved < 0 or resolved >= num_layers:
            raise ValueError(
                f"vision_multilayer_indices entry {raw_index} is out of range for "
                f"{num_layers} vision encoder layers"
            )
        if resolved == num_layers - 1:
            raise ValueError(
                f"vision_multilayer_indices entry {raw_index} selects the final encoder "
                f"layer ({num_layers - 1}), which is redundant with last_hidden_state"
            )
        if resolved in seen:
            raise ValueError(
                f"vision_multilayer_indices contains duplicate layer index {resolved} "
                f"(from {raw_indices!r})"
            )
        seen.add(resolved)
        normalized.append(resolved)
    return tuple(normalized)


def _validated_pooling_head_probe(
    vision_model: torch.nn.Module,
    hidden_dim: int,
) -> torch.Tensor:
    if not getattr(vision_model, "use_head", False):
        raise ValueError(
            "vision_pool_mode='part_map' requires vision_model.use_head to be enabled"
        )
    head = getattr(vision_model, "head", None)
    if head is None:
        raise ValueError(
            "vision_pool_mode='part_map' requires vision_model.head"
        )
    probe = getattr(head, "probe", None)
    if not isinstance(probe, torch.Tensor) or tuple(probe.shape) != (1, 1, hidden_dim):
        raise ValueError(
            "vision_pool_mode='part_map' requires vision_model.head.probe with shape "
            f"(1, 1, {hidden_dim})"
        )
    for attr in ("attention", "layernorm", "mlp"):
        if not callable(getattr(head, attr, None)):
            raise ValueError(
                f"vision_pool_mode='part_map' requires callable vision_model.head.{attr}"
            )
    return probe


def _part_stripe_bounds(
    patches_height: int,
    part_splits: tuple[float, ...],
) -> tuple[tuple[int, int], ...]:
    boundaries = (
        0,
        *(int(round(split * patches_height)) for split in part_splits),
        patches_height,
    )
    bounds: list[tuple[int, int]] = []
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if end <= start:
            raise ValueError(
                f"vision_part_splits={part_splits} produces an empty stripe "
                f"(index {index}, rows [{start}:{end})) for patch grid height "
                f"{patches_height}"
            )
        bounds.append((start, end))
    return tuple(bounds)


def _run_attention_pooling_head(
    head: torch.nn.Module,
    probe: torch.Tensor,
    hidden_state: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply SigLIP's attention pooling head with an explicit probe without mutating ``head.probe``."""
    batch_size = hidden_state.shape[0]
    batched_probe = probe.repeat(batch_size, 1, 1)
    if attention_mask is not None:
        target_len, source_len = batched_probe.shape[1], hidden_state.shape[1]
        attn_mask = create_bidirectional_mask(
            config=head.config,
            inputs_embeds=batched_probe,
            attention_mask=attention_mask,
            encoder_hidden_states=hidden_state,
        )
        if attn_mask is not None:
            attn_mask = attn_mask.repeat(1, head.num_heads, target_len, 1)
            attn_mask = attn_mask.reshape(-1, target_len, source_len)
            if attn_mask.dtype == torch.bool:
                attn_mask = torch.where(
                    attn_mask,
                    torch.tensor(
                        0.0, device=attn_mask.device, dtype=batched_probe.dtype
                    ),
                    torch.finfo(batched_probe.dtype).min,
                )
        pooled = head.attention(
            batched_probe, hidden_state, hidden_state, attn_mask=attn_mask
        )[0]
    else:
        pooled = head.attention(batched_probe, hidden_state, hidden_state)[0]
    residual = pooled
    pooled = head.layernorm(pooled)
    pooled = residual + head.mlp(pooled)
    return pooled[:, 0]


def _pooler_output(output: Any, owner: str) -> torch.Tensor:
    pooler_output = getattr(output, "pooler_output", None)
    if not isinstance(pooler_output, torch.Tensor):
        raise TypeError(f"{owner} output must expose tensor pooler_output")
    return pooler_output


def _last_hidden_state(output: Any) -> torch.Tensor:
    last_hidden_state = getattr(output, "last_hidden_state", None)
    if not isinstance(last_hidden_state, torch.Tensor):
        raise TypeError("SigLIP 2 encoder output must expose tensor last_hidden_state")
    return last_hidden_state


def _require_positive(value: int, name: str) -> None:
    if value < 1:
        raise ValueError(f"{name} must be positive")


DEFAULT_EPS = 1e-12
SIE_INIT_STD = 0.02
