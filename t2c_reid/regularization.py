"""Regularization utilities for SigLIP 2 ReID fine-tuning (Pack A1).

Includes:
- :class:`L2SPRegularizer`: decoupled AdamW-style pull toward pretrained weights.
- :func:`apply_vision_attention_dropout`: propagates attention dropout directly
  onto every ``SiglipAttention`` block in ``vision_model.encoder.layers``.
- :func:`attach_vision_drop_path`: zero-``state_dict``-diff stochastic depth
  forward hooks compatible with Hugging Face ``GradientCheckpointingLayer``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from typing import Any

import torch
from torch.utils.hooks import RemovableHandle


def _validate_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _validate_drop_probability(value: float, name: str) -> float:
    prob = _validate_finite_float(value, name)
    if prob < 0.0 or prob >= 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0), got {prob!r}")
    return prob


def _reference_dtype(
    tensor: torch.Tensor,
    device: torch.device,
    storage_dtype: torch.dtype | None,
) -> torch.dtype:
    if storage_dtype is not None:
        return storage_dtype
    if device.type == "cuda" and tensor.dtype in (torch.float32, torch.bfloat16):
        return torch.bfloat16
    return tensor.dtype


class L2SPRegularizer:
    """Decoupled AdamW-style L2-SP regularizer pulling weights toward ``p0``.

    Snapshots selected pretrained parameters once (storing references in BF16
    on CUDA for FP32/BF16 weights to halve VRAM overhead) and applies::

        p <- p + (lr * weight) * (p0 - p)

    in-place under ``torch.no_grad()`` after each successful optimizer step.
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        weight: float,
        *,
        storage_dtype: torch.dtype | None = None,
    ):
        weight_value = _validate_finite_float(weight, "weight")
        if weight_value < 0.0:
            raise ValueError(f"weight must be >= 0.0, got {weight_value!r}")
        if storage_dtype is not None and not isinstance(storage_dtype, torch.dtype):
            raise TypeError(
                f"storage_dtype must be a torch.dtype or None, got {type(storage_dtype).__name__}"
            )
        self.weight = weight_value
        self._storage_dtype = storage_dtype
        self._references: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for param in parameters:
            if not isinstance(param, torch.Tensor):
                raise TypeError(
                    f"L2SPRegularizer expects tensor parameters, got {type(param).__name__}"
                )
            if not param.is_floating_point():
                raise ValueError(
                    f"L2SPRegularizer requires floating-point tensors, got {param.dtype}"
                )
            key = id(param)
            if key in self._references:
                continue
            target_dtype = _reference_dtype(param, param.device, storage_dtype)
            snapshot = param.detach().to(
                device=param.device, dtype=target_dtype, copy=True
            )
            self._references[key] = (param, snapshot)

    @classmethod
    def from_module(
        cls,
        module: torch.nn.Module,
        weight: float,
        *,
        matrix_only: bool = True,
        storage_dtype: torch.dtype | None = None,
    ) -> L2SPRegularizer:
        params = (
            param
            for param in module.parameters()
            if param.is_floating_point() and (not matrix_only or param.ndim > 1)
        )
        return cls(params, weight, storage_dtype=storage_dtype)

    @property
    def num_parameters(self) -> int:
        return len(self._references)

    def reference_for(self, param: torch.Tensor) -> torch.Tensor | None:
        entry = self._references.get(id(param))
        if entry is None:
            return None
        tracked, reference = entry
        return reference if tracked is param else None

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> L2SPRegularizer:
        """Move all stored ``p0`` snapshots to ``device`` (and compact dtype)."""

        target_device = torch.device(device)
        effective_dtype = dtype if dtype is not None else self._storage_dtype
        if effective_dtype is not None and not isinstance(effective_dtype, torch.dtype):
            raise TypeError(
                f"dtype must be a torch.dtype or None, got {type(effective_dtype).__name__}"
            )
        for key, (param, reference) in list(self._references.items()):
            target_dtype = _reference_dtype(reference, target_device, effective_dtype)
            self._references[key] = (
                param,
                reference.to(device=target_device, dtype=target_dtype),
            )
        return self

    @torch.no_grad()
    def step(self, optimizer: torch.optim.Optimizer) -> int:
        """Apply one decoupled L2-SP pull for every tracked parameter in ``optimizer``."""

        if self.weight == 0.0 or not self._references:
            return 0
        updated = 0
        for group in optimizer.param_groups:
            lr = float(group.get("lr", 0.0))
            if lr == 0.0:
                continue
            alpha = lr * self.weight
            for param in group["params"]:
                entry = self._references.get(id(param))
                if entry is None:
                    continue
                tracked, reference = entry
                if tracked is not param:
                    continue
                ref = reference.to(device=param.device, dtype=param.dtype)
                param.add_(ref - param, alpha=alpha)
                updated += 1
        return updated


def _vision_encoder_layers(
    vision_model: torch.nn.Module,
) -> torch.nn.ModuleList | Sequence[torch.nn.Module]:
    encoder = getattr(vision_model, "encoder", None)
    layers = getattr(encoder, "layers", None) if encoder is not None else None
    if (
        layers is None
        or isinstance(layers, (str, bytes))
        or not isinstance(layers, (torch.nn.ModuleList, Sequence))
        or len(layers) == 0
    ):
        raise ValueError(
            "vision_model must expose a non-empty vision_model.encoder.layers sequence"
        )
    return layers


def apply_vision_attention_dropout(
    vision_model: torch.nn.Module,
    dropout: float,
) -> int:
    """Set attention dropout on ``vision_model.config`` and every encoder block.

    Transformers' ``SiglipAttention.__init__`` caches ``config.attention_dropout``
    as a plain float attribute, so mutating ``config`` after construction has no
    effect unless every ``layer.self_attn.dropout`` is updated directly.
    """

    prob = _validate_drop_probability(dropout, "dropout")
    config = getattr(vision_model, "config", None)
    if config is None:
        raise ValueError("vision_model must expose a config attribute")
    layers = _vision_encoder_layers(vision_model)
    for idx, layer in enumerate(layers):
        self_attn = getattr(layer, "self_attn", None)
        if self_attn is None or not hasattr(self_attn, "dropout"):
            raise ValueError(
                f"vision_model.encoder.layers[{idx}] must expose self_attn.dropout"
            )
    config.attention_dropout = prob
    for layer in layers:
        layer.self_attn.dropout = prob
    return len(layers)


def drop_path(
    hidden_states: torch.Tensor,
    drop_prob: float,
    training: bool,
) -> torch.Tensor:
    """Apply per-sample inverted stochastic depth along batch dimension 0."""

    if drop_prob == 0.0 or not training:
        return hidden_states
    if hidden_states.ndim < 1:
        raise ValueError("drop_path expects a tensor with a batch dimension")
    keep_prob = 1.0 - drop_prob
    shape = (hidden_states.shape[0],) + (1,) * (hidden_states.ndim - 1)
    keep_mask = (
        torch.rand(shape, dtype=torch.float32, device=hidden_states.device)
        < keep_prob
    )
    scale = keep_mask.to(dtype=torch.float32).div_(keep_prob).to(dtype=hidden_states.dtype)
    return hidden_states * scale


def _make_drop_path_hook(prob: float):
    def _hook(
        module: torch.nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> Any:
        if not module.training or prob == 0.0:
            return output
        if isinstance(output, tuple):
            if not output or not isinstance(output[0], torch.Tensor):
                raise TypeError(
                    "DropPath hook expected a Tensor as the first tuple output"
                )
            return (drop_path(output[0], prob, training=True), *output[1:])
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"DropPath hook expected a Tensor or tuple output, got {type(output).__name__}"
            )
        return drop_path(output, prob, training=True)

    return _hook


def attach_vision_drop_path(
    vision_model: torch.nn.Module,
    drop_path_rate: float,
) -> list[RemovableHandle]:
    """Attach linear-schedule DropPath hooks to ``self_attn`` and ``mlp`` blocks.

    Hooks run inside ``GradientCheckpointingLayer.__call__`` so RNG state is
    preserved during non-reentrant activation recomputation while keeping
    ``vision_model.state_dict()`` completely unchanged.
    """

    rate = _validate_drop_probability(drop_path_rate, "drop_path_rate")
    if rate == 0.0:
        return []
    layers = _vision_encoder_layers(vision_model)
    num_layers = len(layers)
    for idx, layer in enumerate(layers):
        self_attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if not isinstance(self_attn, torch.nn.Module):
            raise ValueError(
                f"vision_model.encoder.layers[{idx}] must expose an nn.Module self_attn"
            )
        if not isinstance(mlp, torch.nn.Module):
            raise ValueError(
                f"vision_model.encoder.layers[{idx}] must expose an nn.Module mlp"
            )

    handles: list[RemovableHandle] = []
    denom = max(1, num_layers - 1)
    for idx, layer in enumerate(layers):
        prob = rate * idx / denom
        if prob <= 0.0:
            continue
        handles.append(layer.self_attn.register_forward_hook(_make_drop_path_hook(prob)))
        handles.append(layer.mlp.register_forward_hook(_make_drop_path_hook(prob)))
    return handles
