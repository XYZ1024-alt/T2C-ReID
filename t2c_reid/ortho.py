"""Prototype-Guided Orthogonal Subspace projection for T2C-ReID.

Implements the three core mechanisms of Prototype-Guided Orthogonal Subspace TFC:

1. **SigLIP 2 text nuisance prior** (:func:`build_nuisance_prior_basis`):
   encodes a compact, domain-general grouped vocabulary of non-biometric
   attributes (clothing style, colors/patterns, carry-on accessories, lighting,
   viewpoint/quality) through the frozen SigLIP 2 text tower, subtracts each
   group's mean vector to eliminate the shared "person photo" cone direction,
   and extracts the top-``r`` right singular vectors in FP32 to form an
   orthonormal prior basis ``B_0`` of shape ``[r, D]``.
2. **Instance-adaptive low-rank nuisance basis maker & orthogonal projection**
   (:class:`NuisanceSubspaceProjector`): refines ``B_0`` per image via a
   lightweight zero-initialized bottleneck cross-attention over vision patch
   tokens ``last_hidden_state``, orthonormalizes the basis strictly in FP32 via
   Cholesky Gram factorization (``G = M_hat M_hat^T + eps I_r``), and projects
   out the nuisance subspace with a deterministic warmup strength
   ``gamma(epoch)`` (:class:`OrthoStrengthSchedule`). Optionally applies the
   static image-free global prior projection ``I - B_0^T B_0`` to Stage-2
   retrieval text and TFC text teachers without breaking camera-text caching.
3. **Label-free camera-prototype difference self-supervision**
   (:class:`RawVisualPrototypeBank`): tracks pre-projection ``(pid, camera)``
   unit visual prototypes ``V_raw[y, c]`` in FP32 buffers with transaction
   rollback for FP16 GradScaler safety. Same-identity cross-camera differences
   ``Delta = V_raw[y, c] - V_raw[y, c']`` are Gram-Schmidt orthogonalized
   against the cross-camera identity center ``mu_y`` so ``L_delta`` and
   ``L_bio`` are algebraically conflict-free for any camera count ``C >= 2``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from t2c_reid.features import l2_normalize

ORTHO_MODE_ADAPTIVE = "adaptive"
ORTHO_MODE_STATIC = "static"
ORTHO_MODE_SPECTRAL = "spectral"
ORTHO_MODE_SPECTRAL_POST = "spectral_post"
ORTHO_SPECTRAL_MODES = (ORTHO_MODE_SPECTRAL, ORTHO_MODE_SPECTRAL_POST)
ORTHO_MODES = (
    ORTHO_MODE_ADAPTIVE,
    ORTHO_MODE_STATIC,
    ORTHO_MODE_SPECTRAL,
    ORTHO_MODE_SPECTRAL_POST,
)

ORTHO_PRIOR_UNIFIED = "unified"
ORTHO_PRIOR_CLOTHES = "clothes"
ORTHO_PRIOR_CAMERA_ENV = "camera_env"
ORTHO_PRIOR_PRESETS = (
    ORTHO_PRIOR_UNIFIED,
    ORTHO_PRIOR_CLOTHES,
    ORTHO_PRIOR_CAMERA_ENV,
)

DEFAULT_ORTHO_ATTN_DIM = 256
DEFAULT_ORTHO_NUM_HEADS = 4
DEFAULT_ORTHO_DROPOUT = 0.1
DEFAULT_ORTHO_MAX_STRENGTH = 1.0
DEFAULT_ORTHO_WARMUP_EPOCHS = 2
DEFAULT_ORTHO_LOSS_WEIGHT = 0.5
DEFAULT_ORTHO_DELTA_WEIGHT = 1.0
DEFAULT_ORTHO_BIO_WEIGHT = 1.0
DEFAULT_ORTHO_PRIOR_WEIGHT = 0.1
DEFAULT_ORTHO_PROTO_MOMENTUM = 0.5
DEFAULT_ORTHO_PROTO_TAIL_MOMENTUM = 0.9
DEFAULT_ORTHO_CLASS_BALANCE_BETA = 0.9999
DEFAULT_ORTHO_CHOLESKY_EPS = 1e-6
DEFAULT_ORTHO_DELTA_NORM_MIN = 1e-3
DEFAULT_ORTHO_SPECTRAL_MOMENTUM = 0.8
DEFAULT_ORTHO_SPECTRAL_UPDATE_INTERVAL = 16
DEFAULT_ORTHO_SPECTRAL_PRIOR_RANK = 48

_GARMENT_TOP_PROMPTS: tuple[str, ...] = (
    "a photo of a person wearing a t-shirt .",
    "a photo of a person wearing a long sleeve shirt .",
    "a photo of a person wearing a polo shirt .",
    "a photo of a person wearing a sweater .",
    "a photo of a person wearing a hoodie .",
    "a photo of a person wearing a sweatshirt .",
    "a photo of a person wearing a jacket .",
    "a photo of a person wearing a coat .",
    "a photo of a person wearing a blazer .",
    "a photo of a person wearing a vest .",
    "a photo of a person wearing a cardigan .",
    "a photo of a person wearing a windbreaker .",
    "a photo of a person wearing a tank top .",
    "a photo of a person wearing a down jacket .",
)

_GARMENT_BOTTOM_PROMPTS: tuple[str, ...] = (
    "a photo of a person wearing jeans .",
    "a photo of a person wearing trousers .",
    "a photo of a person wearing sweatpants .",
    "a photo of a person wearing shorts .",
    "a photo of a person wearing a skirt .",
    "a photo of a person wearing a dress .",
    "a photo of a person wearing leggings .",
    "a photo of a person wearing cargo pants .",
    "a photo of a person wearing a tracksuit .",
    "a photo of a person wearing a raincoat .",
)

_COLOR_PATTERN_PROMPTS: tuple[str, ...] = (
    "a photo of a person wearing black clothes .",
    "a photo of a person wearing white clothes .",
    "a photo of a person wearing gray clothes .",
    "a photo of a person wearing red clothes .",
    "a photo of a person wearing blue clothes .",
    "a photo of a person wearing navy clothes .",
    "a photo of a person wearing green clothes .",
    "a photo of a person wearing yellow clothes .",
    "a photo of a person wearing orange clothes .",
    "a photo of a person wearing pink clothes .",
    "a photo of a person wearing purple clothes .",
    "a photo of a person wearing brown clothes .",
    "a photo of a person wearing beige clothes .",
    "a photo of a person wearing striped clothes .",
    "a photo of a person wearing plaid clothes .",
    "a photo of a person wearing patterned clothes .",
)

_ACCESSORIES_PROMPTS: tuple[str, ...] = (
    "a photo of a person carrying a backpack .",
    "a photo of a person carrying a shoulder bag .",
    "a photo of a person carrying a handbag .",
    "a photo of a person holding an umbrella .",
    "a photo of a person wearing a hat .",
    "a photo of a person wearing a baseball cap .",
    "a photo of a person wearing sunglasses .",
    "a photo of a person wearing a scarf .",
)

_LIGHTING_SCENE_PROMPTS: tuple[str, ...] = (
    "a photo of a person in bright outdoor sunlight .",
    "a photo of a person in overcast daylight .",
    "a photo of a person in dim shadow .",
    "a photo of a person in harsh backlight .",
    "a photo of a person under indoor fluorescent lighting .",
    "a photo of a person under warm indoor lighting .",
    "a photo of a person under nighttime street light .",
    "a photo of a person with overexposed glare .",
    "a photo of a person on an outdoor sidewalk .",
    "a photo of a person in an indoor corridor .",
)

_VIEWPOINT_QUALITY_PROMPTS: tuple[str, ...] = (
    "a front view photo of a person .",
    "a back view photo of a person .",
    "a left side profile photo of a person .",
    "a right side profile photo of a person .",
    "a high-angle surveillance camera photo of a person .",
    "a distant low resolution photo of a person .",
    "a motion blurred photo of a person .",
    "a partially occluded photo of a person .",
)

_PRESET_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = {
    ORTHO_PRIOR_UNIFIED: (
        _GARMENT_TOP_PROMPTS,
        _GARMENT_BOTTOM_PROMPTS,
        _COLOR_PATTERN_PROMPTS,
        _ACCESSORIES_PROMPTS,
        _LIGHTING_SCENE_PROMPTS,
        _VIEWPOINT_QUALITY_PROMPTS,
    ),
    ORTHO_PRIOR_CLOTHES: (
        _GARMENT_TOP_PROMPTS,
        _GARMENT_BOTTOM_PROMPTS,
        _COLOR_PATTERN_PROMPTS,
        _ACCESSORIES_PROMPTS,
    ),
    ORTHO_PRIOR_CAMERA_ENV: (
        _LIGHTING_SCENE_PROMPTS,
        _VIEWPOINT_QUALITY_PROMPTS,
    ),
}


def nuisance_prompt_groups(preset: str = ORTHO_PRIOR_UNIFIED) -> tuple[tuple[str, ...], ...]:
    """Return grouped natural-language nuisance attribute prompts for ``preset``."""

    if preset not in _PRESET_GROUPS:
        raise ValueError(
            f"unsupported ortho_prior_preset {preset!r}; expected one of {ORTHO_PRIOR_PRESETS}"
        )
    return _PRESET_GROUPS[preset]


def max_prior_rank_for_preset(preset: str = ORTHO_PRIOR_UNIFIED) -> int:
    """Maximum centered degrees of freedom available in ``preset``."""

    groups = nuisance_prompt_groups(preset)
    return sum(len(group) - 1 for group in groups)


def build_nuisance_prior_basis(
    text_encoder: Any,
    tokenizer: Any,
    *,
    rank: int,
    preset: str = ORTHO_PRIOR_UNIFIED,
    prompt_groups: Sequence[Sequence[str]] | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Encode grouped nuisance phrases and extract top-``rank`` FP32 SVD basis ``[rank, D]``.

    Each semantic group is mean-centered and balanced by ``1 / sqrt(m_g)`` before
    concatenation so the resulting singular vectors capture within-category
    attribute contrasts (e.g. jacket vs t-shirt, sunlight vs shadow) rather than
    the shared "person photo" cone mean.
    """

    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"rank must be a positive integer, got {rank!r}")
    groups = (
        nuisance_prompt_groups(preset)
        if prompt_groups is None
        else tuple(tuple(str(text) for text in group) for group in prompt_groups)
    )
    if not groups or any(len(group) < 2 for group in groups):
        raise ValueError("each nuisance prompt group must contain at least 2 phrases")
    max_dof = sum(len(group) - 1 for group in groups)
    if rank > max_dof:
        raise ValueError(
            f"ortho_nuisance_rank={rank} exceeds the {max_dof} centered degrees of "
            f"freedom available in preset {preset!r}"
        )

    encode_token_ids = getattr(text_encoder, "encode_token_ids", None)
    if not callable(encode_token_ids):
        raise TypeError(
            "text_encoder must expose encode_token_ids(token_id_sequences, device=...) "
            "to build the SigLIP 2 nuisance prior basis"
        )
    if tokenizer is None:
        raise ValueError("a SigLIP 2 tokenizer is required to build the nuisance prior basis")

    all_phrases = [phrase for group in groups for phrase in group]
    token_id_sequences: list[tuple[int, ...]] = []
    for phrase in all_phrases:
        encoded = tokenizer(phrase, add_special_tokens=False)
        input_ids = encoded["input_ids"]
        ids = tuple(int(token_id) for token_id in input_ids)
        if not ids:
            raise ValueError(f"nuisance prompt {phrase!r} encoded to no token ids")
        token_id_sequences.append(ids)

    target_device = _resolve_encoder_device(text_encoder, device)
    siglip2_model = getattr(text_encoder, "siglip2_model", None)
    text_tower = getattr(siglip2_model, "text_model", None)
    was_training = bool(getattr(text_tower, "training", False))
    if isinstance(text_tower, nn.Module):
        text_tower.eval()
    try:
        with torch.no_grad(), torch.autocast(
            device_type=target_device.type, enabled=False
        ):
            embeddings = encode_token_ids(token_id_sequences, device=target_device)
            embeddings = l2_normalize(embeddings.detach().float())
    finally:
        if isinstance(text_tower, nn.Module):
            text_tower.train(was_training)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(all_phrases):
        raise ValueError(
            f"unexpected nuisance text embedding shape {tuple(embeddings.shape)}; "
            f"expected ({len(all_phrases)}, D)"
        )
    feature_dim = int(embeddings.shape[1])
    if rank >= feature_dim:
        raise ValueError(
            f"ortho_nuisance_rank={rank} must be strictly less than feature_dim={feature_dim}"
        )

    centered_blocks: list[torch.Tensor] = []
    offset = 0
    for group in groups:
        size = len(group)
        block = embeddings[offset : offset + size]
        offset += size
        centered = (block - block.mean(dim=0, keepdim=True)) / math.sqrt(float(size))
        centered_blocks.append(centered)
    centered_matrix = torch.cat(centered_blocks, dim=0)

    # Full FP32 SVD on [M, D]; Vh rows are exact orthonormal right singular vectors.
    with torch.no_grad(), torch.autocast(device_type=target_device.type, enabled=False):
        _, singular_values, vh = torch.linalg.svd(centered_matrix, full_matrices=False)
        if singular_values.shape[0] < rank:
            raise ValueError(
                f"SVD produced only {singular_values.shape[0]} components for rank={rank}"
            )
        basis = vh[:rank].contiguous().float()
        if not bool(torch.all(torch.isfinite(basis))):
            raise ValueError("nuisance prior basis contains non-finite values")
        # Re-orthonormalize via reduced QR on [D, rank] for tight FP32 precision.
        q, _ = torch.linalg.qr(basis.transpose(0, 1), mode="reduced")
        return q.transpose(0, 1).contiguous().float()


def cholesky_orthonormalize(
    basis: torch.Tensor,
    *,
    eps: float = DEFAULT_ORTHO_CHOLESKY_EPS,
) -> torch.Tensor:
    """Orthonormalize ``basis`` ``[..., r, D]`` to ``[..., D, r]`` strictly in FP32.

    Row-normalizes ``basis`` before forming the regularized Gram matrix
    ``G = M_hat M_hat^T + eps I_r`` so ``eps`` is strictly scale-invariant and
    ``G`` stays strictly positive definite even under rank collapse. Unlike
    ``eigh``, Cholesky has no degenerate-eigenvalue backward singularity when
    initialized at an already-orthonormal prior ``B_0``.
    """

    if basis.ndim not in (2, 3):
        raise ValueError(
            f"basis must have shape [r, D] or [B, r, D], got {tuple(basis.shape)}"
        )
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"cholesky eps must be finite and positive, got {eps!r}")
    rank, feature_dim = int(basis.shape[-2]), int(basis.shape[-1])
    if rank < 1 or rank >= feature_dim:
        raise ValueError(
            f"basis rank {rank} must satisfy 1 <= rank < feature_dim ({feature_dim})"
        )

    squeeze_batch = basis.ndim == 2
    with torch.autocast(device_type=basis.device.type, enabled=False):
        m = basis.float()
        if squeeze_batch:
            m = m.unsqueeze(0)
        m_hat = F.normalize(m, p=2.0, dim=-1, eps=max(eps, 1e-8))
        eye = torch.eye(rank, device=m.device, dtype=torch.float32).unsqueeze(0)
        gram = torch.bmm(m_hat, m_hat.transpose(-1, -2)) + float(eps) * eye
        chol = torch.linalg.cholesky(gram)
        u_t = torch.linalg.solve_triangular(chol, m_hat, upper=False)
        u = u_t.transpose(-1, -2).contiguous()
        return u[0] if squeeze_batch else u


def spectral_top_eigenvectors(matrix: torch.Tensor, rank: int) -> torch.Tensor:
    """Return top-``rank`` orthonormal eigenvectors ``[D, rank]`` of symmetric ``matrix`` in FP32."""

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"spectral matrix must be square [D, D], got {tuple(matrix.shape)}"
        )
    feature_dim = int(matrix.shape[0])
    if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank < feature_dim:
        raise ValueError(
            f"rank must satisfy 1 <= rank < feature_dim ({feature_dim}), got {rank!r}"
        )
    with torch.no_grad(), torch.autocast(device_type=matrix.device.type, enabled=False):
        m = matrix.detach().float()
        sym = 0.5 * (m + m.transpose(0, 1))
        _, evecs = torch.linalg.eigh(sym)
        return evecs[:, -rank:].flip(dims=[-1]).contiguous().float()


def build_nuisance_prior_covariance(prior_basis_full: torch.Tensor) -> torch.Tensor:
    """Build unit-trace isotropic FP32 prior covariance ``(1/K) B_K^T B_K`` from ``[K, D]`` basis."""

    if prior_basis_full.ndim != 2 or prior_basis_full.shape[0] < 1:
        raise ValueError(
            f"prior_basis_full must have shape [K, D] with K >= 1, got {tuple(prior_basis_full.shape)}"
        )
    with torch.no_grad(), torch.autocast(
        device_type=prior_basis_full.device.type, enabled=False
    ):
        b = prior_basis_full.detach().float()
        cov = torch.matmul(b.transpose(0, 1), b) / float(b.shape[0])
        return (0.5 * (cov + cov.transpose(0, 1))).contiguous().float()


@dataclass(frozen=True)
class OrthoProjectionOutput:
    visual_ortho: torch.Tensor
    basis_u: torch.Tensor
    nuisance_energy: torch.Tensor


@dataclass(frozen=True)
class NuisanceSubspaceProjectorConfig:
    feature_dim: int
    rank: int
    mode: str = ORTHO_MODE_ADAPTIVE
    attn_dim: int = DEFAULT_ORTHO_ATTN_DIM
    num_heads: int = DEFAULT_ORTHO_NUM_HEADS
    dropout: float = DEFAULT_ORTHO_DROPOUT
    detach_tokens: bool = True
    detach_projection: bool = False
    project_text: bool = True
    cholesky_eps: float = DEFAULT_ORTHO_CHOLESKY_EPS
    spectral_momentum: float = DEFAULT_ORTHO_SPECTRAL_MOMENTUM

    def __post_init__(self) -> None:
        if isinstance(self.feature_dim, bool) or not isinstance(self.feature_dim, int) or self.feature_dim < 2:
            raise ValueError("feature_dim must be an integer >= 2")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or not 1 <= self.rank < self.feature_dim:
            raise ValueError(
                f"rank must satisfy 1 <= rank < feature_dim ({self.feature_dim}), got {self.rank!r}"
            )
        if self.mode not in ORTHO_MODES:
            raise ValueError(f"mode must be one of {ORTHO_MODES}, got {self.mode!r}")
        if isinstance(self.attn_dim, bool) or not isinstance(self.attn_dim, int) or self.attn_dim < 1:
            raise ValueError("attn_dim must be a positive integer")
        if isinstance(self.num_heads, bool) or not isinstance(self.num_heads, int) or self.num_heads < 1:
            raise ValueError("num_heads must be a positive integer")
        if self.attn_dim % self.num_heads != 0:
            raise ValueError(
                f"attn_dim ({self.attn_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if not math.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be finite and in [0.0, 1.0)")
        if not math.isfinite(self.cholesky_eps) or self.cholesky_eps <= 0.0:
            raise ValueError("cholesky_eps must be finite and positive")
        if not math.isfinite(self.spectral_momentum) or not 0.0 <= self.spectral_momentum < 1.0:
            raise ValueError("spectral_momentum must be finite and in [0.0, 1.0)")


class NuisanceBasisMaker(nn.Module):
    """Lightweight zero-initialized bottleneck cross-attention basis refiner."""

    def __init__(
        self,
        feature_dim: int,
        attn_dim: int = DEFAULT_ORTHO_ATTN_DIM,
        num_heads: int = DEFAULT_ORTHO_NUM_HEADS,
        dropout: float = DEFAULT_ORTHO_DROPOUT,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.dropout = float(dropout)

        self.query_norm = nn.LayerNorm(feature_dim)
        self.token_norm = nn.LayerNorm(feature_dim)
        self.q_proj = nn.Linear(feature_dim, attn_dim, bias=False)
        self.k_proj = nn.Linear(feature_dim, attn_dim, bias=False)
        self.v_proj = nn.Linear(feature_dim, attn_dim, bias=False)
        self.out_proj = nn.Linear(attn_dim, feature_dim, bias=True)

        self.ffn_norm = nn.LayerNorm(feature_dim)
        self.ffn_in = nn.Linear(feature_dim, attn_dim, bias=True)
        self.ffn_out = nn.Linear(attn_dim, feature_dim, bias=True)

        # Zero-init residual projections so M(x) == B_0 identically at step 0.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.ffn_out.weight)
        nn.init.zeros_(self.ffn_out.bias)

    def forward(
        self,
        prior_basis: torch.Tensor,
        patch_tokens: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_tokens, hidden_dim = patch_tokens.shape
        rank = prior_basis.shape[0]
        if hidden_dim != self.feature_dim:
            raise ValueError(
                f"patch_tokens dim {hidden_dim} does not match feature_dim {self.feature_dim}"
            )

        base = prior_basis.to(device=patch_tokens.device, dtype=patch_tokens.dtype)
        base_batched = base.unsqueeze(0).expand(batch_size, rank, hidden_dim)

        q = self.q_proj(self.query_norm(base_batched))
        tokens_ln = self.token_norm(patch_tokens)
        k = self.k_proj(tokens_ln)
        v = self.v_proj(tokens_ln)

        q = q.view(batch_size, rank, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, rank, self.attn_dim)
        )
        m1 = base_batched + self.out_proj(attn_out)
        ffn_hidden = F.gelu(self.ffn_in(self.ffn_norm(m1)))
        if self.dropout > 0.0 and self.training:
            ffn_hidden = F.dropout(ffn_hidden, p=self.dropout, training=True)
        return m1 + self.ffn_out(ffn_hidden)


class NuisanceSubspaceProjector(nn.Module):
    """Projects visual features onto the orthogonal complement of a low-rank nuisance subspace."""

    def __init__(
        self,
        prior_basis: torch.Tensor,
        config: NuisanceSubspaceProjectorConfig,
        *,
        prior_cov: torch.Tensor | None = None,
    ):
        super().__init__()
        if prior_basis.ndim != 2:
            raise ValueError(
                f"prior_basis must be a rank-2 [r, D] tensor, got {tuple(prior_basis.shape)}"
            )
        if tuple(prior_basis.shape) != (config.rank, config.feature_dim):
            raise ValueError(
                f"prior_basis shape {tuple(prior_basis.shape)} does not match "
                f"({config.rank}, {config.feature_dim})"
            )
        if not bool(torch.all(torch.isfinite(prior_basis))):
            raise ValueError("prior_basis must contain only finite values")

        self.config = config
        self.feature_dim = config.feature_dim
        self.rank = config.rank
        self.mode = config.mode
        self.detach_tokens = bool(config.detach_tokens)
        self.detach_projection = bool(config.detach_projection)
        self.project_text_enabled = bool(config.project_text)
        self.cholesky_eps = float(config.cholesky_eps)
        self.spectral_momentum = float(config.spectral_momentum)

        self.register_buffer(
            "prior_basis",
            prior_basis.detach().float().clone().contiguous(),
        )
        self.basis_maker: NuisanceBasisMaker | None = (
            NuisanceBasisMaker(
                feature_dim=config.feature_dim,
                attn_dim=config.attn_dim,
                num_heads=config.num_heads,
                dropout=config.dropout,
            )
            if config.mode == ORTHO_MODE_ADAPTIVE
            else None
        )
        self._cached_spectral_basis: torch.Tensor | None = None
        self._cached_cov_snapshot: torch.Tensor | None = None
        if config.mode in ORTHO_SPECTRAL_MODES:
            resolved_cov = (
                build_nuisance_prior_covariance(self.prior_basis)
                if prior_cov is None
                else prior_cov.detach().float().clone()
            )
            if tuple(resolved_cov.shape) != (config.feature_dim, config.feature_dim):
                raise ValueError(
                    f"prior_cov shape {tuple(resolved_cov.shape)} does not match "
                    f"({config.feature_dim}, {config.feature_dim})"
                )
            if not bool(torch.all(torch.isfinite(resolved_cov))):
                raise ValueError("prior_cov must contain only finite values")
            resolved_cov = (0.5 * (resolved_cov + resolved_cov.transpose(0, 1))).contiguous()
            self.register_buffer("prior_cov", resolved_cov)
            self.register_buffer("nuisance_cov", resolved_cov.clone())

    def spectral_basis(self) -> torch.Tensor:
        """Return cached FP32 top-``rank`` eigenvectors ``[D, r]`` of ``nuisance_cov``."""

        if self.mode not in ORTHO_SPECTRAL_MODES:
            raise RuntimeError(
                f"spectral_basis() is only valid in {ORTHO_SPECTRAL_MODES}, got {self.mode!r}"
            )
        cov = self.nuisance_cov
        if (
            self._cached_spectral_basis is None
            or self._cached_cov_snapshot is None
            or self._cached_cov_snapshot.device != cov.device
            or not torch.equal(self._cached_cov_snapshot, cov)
        ):
            self._cached_spectral_basis = spectral_top_eigenvectors(cov, self.rank)
            self._cached_cov_snapshot = cov.detach().clone()
        return self._cached_spectral_basis

    @torch.no_grad()
    def set_spectral_covariance(
        self,
        delta_cov: torch.Tensor,
        bio_cov: torch.Tensor,
        *,
        delta_weight: float = DEFAULT_ORTHO_DELTA_WEIGHT,
        bio_weight: float = 0.0,
        prior_weight: float = 1.0,
    ) -> bool:
        """Directly write exact calibrated spectral covariance into ``nuisance_cov``."""

        return self.update_spectral_covariance(
            delta_cov,
            bio_cov,
            coverage=1.0,
            delta_weight=delta_weight,
            bio_weight=bio_weight,
            prior_weight=prior_weight,
            momentum=0.0,
        )

    @torch.no_grad()
    def update_spectral_covariance(
        self,
        delta_cov: torch.Tensor,
        bio_cov: torch.Tensor,
        *,
        coverage: float,
        delta_weight: float = DEFAULT_ORTHO_DELTA_WEIGHT,
        bio_weight: float = 0.0,
        prior_weight: float = 1.0,
        momentum: float | None = None,
    ) -> bool:
        """Blend ``S = (w_d Sigma_Delta - w_b Sigma_mu + w_p Sigma_prior) / (w_d + w_p)`` into ``nuisance_cov``."""

        if self.mode not in ORTHO_SPECTRAL_MODES:
            return False
        if not math.isfinite(coverage) or coverage <= 0.0:
            return False
        if delta_weight == 0.0 and bio_weight == 0.0 and prior_weight == 0.0:
            return False
        with torch.autocast(device_type=self.nuisance_cov.device.type, enabled=False):
            d_cov = delta_cov.detach().to(device=self.nuisance_cov.device, dtype=torch.float32)
            b_cov = bio_cov.detach().to(device=self.nuisance_cov.device, dtype=torch.float32)
            p_cov = self.prior_cov.detach().float()
            if not (bool(torch.all(torch.isfinite(d_cov))) and bool(torch.all(torch.isfinite(b_cov)))):
                return False
            denom = max(float(delta_weight) + float(prior_weight), 1e-6)
            target = (
                float(delta_weight) * d_cov
                - float(bio_weight) * b_cov
                + float(prior_weight) * p_cov
            ) / denom
            target = 0.5 * (target + target.transpose(0, 1))
            if not bool(torch.all(torch.isfinite(target))):
                return False
            m = self.spectral_momentum if momentum is None else float(momentum)
            if not math.isfinite(m) or not 0.0 <= m < 1.0:
                raise ValueError(f"spectral momentum must be in [0.0, 1.0), got {m!r}")
            alpha = (1.0 - m) * min(1.0, max(0.0, float(coverage)))
            self.nuisance_cov.mul_(1.0 - alpha).add_(target, alpha=alpha)
            self.nuisance_cov.copy_(0.5 * (self.nuisance_cov + self.nuisance_cov.transpose(0, 1)))
            self._cached_cov_snapshot = None
            return True

    def forward(
        self,
        visual_raw: torch.Tensor,
        patch_tokens: torch.Tensor | None = None,
        *,
        strength: float = 1.0,
    ) -> OrthoProjectionOutput:
        if visual_raw.ndim != 2 or visual_raw.shape[1] != self.feature_dim:
            raise ValueError(
                f"visual_raw must have shape [B, {self.feature_dim}], got {tuple(visual_raw.shape)}"
            )
        if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
            raise ValueError(f"ortho projection strength must be in [0.0, 1.0], got {strength!r}")
        batch_size = int(visual_raw.shape[0])

        if self.mode in ORTHO_SPECTRAL_MODES:
            basis_u = (
                self.spectral_basis()
                .unsqueeze(0)
                .expand(batch_size, self.feature_dim, self.rank)
            )
        elif self.basis_maker is None:
            basis_u = (
                self.prior_basis.float()
                .transpose(0, 1)
                .unsqueeze(0)
                .expand(batch_size, self.feature_dim, self.rank)
            )
        else:
            if patch_tokens is None:
                raise ValueError(
                    "patch_tokens are required for adaptive NuisanceSubspaceProjector"
                )
            if patch_tokens.ndim != 3 or patch_tokens.shape[0] != batch_size or patch_tokens.shape[2] != self.feature_dim:
                raise ValueError(
                    f"patch_tokens must have shape [{batch_size}, N, {self.feature_dim}], "
                    f"got {tuple(patch_tokens.shape)}"
                )
            tokens = patch_tokens.detach() if self.detach_tokens else patch_tokens
            raw_basis = self.basis_maker(self.prior_basis, tokens)
            basis_u = cholesky_orthonormalize(raw_basis, eps=self.cholesky_eps)

        with torch.autocast(device_type=visual_raw.device.type, enabled=False):
            fv = visual_raw.float()
            u_fp32 = basis_u.float()
            u_proj = u_fp32.detach() if self.detach_projection else u_fp32
            coords = torch.bmm(fv.unsqueeze(1), u_proj).squeeze(1)
            nuisance_component = torch.bmm(u_proj, coords.unsqueeze(-1)).squeeze(-1)
            fv_norm_sq = (fv * fv).sum(dim=-1).clamp_min(1e-12)
            nuis_norm_sq = (coords * coords).sum(dim=-1)
            nuisance_energy = (nuis_norm_sq / fv_norm_sq).mean().detach()
            if strength == 0.0:
                visual_ortho = visual_raw
            else:
                visual_ortho = (fv - float(strength) * nuisance_component).to(
                    dtype=visual_raw.dtype
                )

        return OrthoProjectionOutput(
            visual_ortho=visual_ortho,
            basis_u=u_fp32,
            nuisance_energy=nuisance_energy,
        )

    def project_text(
        self,
        text_features: torch.Tensor,
        *,
        strength: float = 1.0,
    ) -> torch.Tensor:
        """Apply image-free global nuisance projection strictly in FP32.

        In spectral modes (``spectral`` / ``spectral_post``), projects text with
        the shared spectral basis ``I - strength * U U^T`` so visual and text
        embeddings occupy the exact same biometric complement; in ``static`` /
        ``adaptive`` modes, applies the frozen text prior ``I - B_0^T B_0``.
        """

        if text_features.ndim != 2 or text_features.shape[1] != self.feature_dim:
            raise ValueError(
                f"text_features must have shape [B, {self.feature_dim}], "
                f"got {tuple(text_features.shape)}"
            )
        if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
            raise ValueError(f"ortho projection strength must be in [0.0, 1.0], got {strength!r}")
        with torch.autocast(device_type=text_features.device.type, enabled=False):
            t = text_features.float()
            if self.mode in ORTHO_SPECTRAL_MODES:
                if strength == 0.0:
                    return l2_normalize(t).to(dtype=text_features.dtype)
                u = self.spectral_basis()
                projected = t - float(strength) * ((t @ u) @ u.transpose(0, 1))
                return l2_normalize(projected).to(dtype=text_features.dtype)
            b0 = self.prior_basis.float()
            projected = t - (t @ b0.transpose(0, 1)) @ b0
            return l2_normalize(projected).to(dtype=text_features.dtype)

    def prior_loss(self, basis_u: torch.Tensor) -> torch.Tensor:
        """Basis-order-invariant Grassmann chordal distance squared to ``B_0``."""

        return subspace_prior_loss(basis_u, self.prior_basis)


@torch.no_grad()
def compute_spectral_covariances_from_features(
    visual_raw: torch.Tensor,
    person_ids: torch.Tensor,
    camera_ids: torch.Tensor,
    *,
    delta_norm_min: float = DEFAULT_ORTHO_DELTA_NORM_MIN,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute exact unit-trace FP32 ``(Sigma_Delta, Sigma_mu, coverage)`` from a full training feature set.

    Groups normalized visual features strictly by ``(person_id, camera_id)``
    with zero clothing labels, forms equal-camera identity centers ``mu_y``,
    Gram-Schmidt orthogonalizes every cross-camera prototype difference against
    ``mu_y``, and returns unit-trace symmetric covariance matrices.
    """

    if visual_raw.ndim != 2 or visual_raw.shape[0] < 1:
        raise ValueError(
            f"visual_raw must have shape [N, D] with N >= 1, got {tuple(visual_raw.shape)}"
        )
    num_samples, feature_dim = int(visual_raw.shape[0]), int(visual_raw.shape[1])
    if person_ids.shape != (num_samples,) or camera_ids.shape != (num_samples,):
        raise ValueError("person_ids and camera_ids must match visual_raw length")

    device = visual_raw.device
    zeros = torch.zeros((feature_dim, feature_dim), device=device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, enabled=False):
        feats = l2_normalize(visual_raw.detach().float())
        pids = person_ids.detach().to(device=device, dtype=torch.long)
        cams = camera_ids.detach().to(device=device, dtype=torch.long)
        unique_pids, pid_inv = torch.unique(pids, sorted=True, return_inverse=True)
        unique_cams, cam_inv = torch.unique(cams, sorted=True, return_inverse=True)
        num_ids = int(unique_pids.shape[0])
        num_cams = int(unique_cams.shape[0])
        if num_cams < 2 or num_ids < 1:
            return zeros, zeros, 0.0

        pair_idx = pid_inv * num_cams + cam_inv
        sums = torch.zeros((num_ids * num_cams, feature_dim), device=device, dtype=torch.float32)
        counts = torch.zeros((num_ids * num_cams,), device=device, dtype=torch.float32)
        sums.index_add_(0, pair_idx, feats)
        counts.index_add_(0, pair_idx, torch.ones((num_samples,), device=device, dtype=torch.float32))
        sums = sums.view(num_ids, num_cams, feature_dim)
        counts = counts.view(num_ids, num_cams)
        present = counts > 0
        protos = torch.where(
            present.unsqueeze(-1),
            l2_normalize(sums / counts.clamp_min(1.0).unsqueeze(-1)),
            torch.zeros_like(sums),
        )

        cam_counts = present.sum(dim=1)
        valid_ids = cam_counts >= 2
        if not bool(torch.any(valid_ids)):
            return zeros, zeros, 0.0
        coverage = float(valid_ids.float().mean().item())

        v_sel = protos[valid_ids]
        p_sel = present[valid_ids]
        mu_sum = (v_sel * p_sel.unsqueeze(-1).float()).sum(dim=1)
        mu_sel = l2_normalize(mu_sum / p_sel.sum(dim=1, keepdim=True).float().clamp_min(1.0))

        tri = torch.triu_indices(num_cams, num_cams, offset=1, device=device)
        c1, c2 = tri[0], tri[1]
        pair_init = p_sel[:, c1] & p_sel[:, c2]
        diff = v_sel[:, c1, :] - v_sel[:, c2, :]
        dot_mu = (diff * mu_sel.unsqueeze(1)).sum(dim=-1, keepdim=True)
        diff_perp = diff - dot_mu * mu_sel.unsqueeze(1)
        diff_norm = torch.linalg.vector_norm(diff_perp, dim=-1)
        pair_valid = pair_init & (diff_norm >= float(delta_norm_min))
        if not bool(torch.any(pair_valid)):
            return zeros, zeros, 0.0

        deltas = diff_perp[pair_valid] / diff_norm[pair_valid].unsqueeze(-1)
        delta_cov = torch.matmul(deltas.transpose(0, 1), deltas) / float(deltas.shape[0])
        delta_cov = (0.5 * (delta_cov + delta_cov.transpose(0, 1))).contiguous()

        bio_cov = torch.matmul(mu_sel.transpose(0, 1), mu_sel) / float(mu_sel.shape[0])
        bio_cov = (0.5 * (bio_cov + bio_cov.transpose(0, 1))).contiguous()
        return delta_cov, bio_cov, coverage


def subspace_prior_loss(
    basis_u: torch.Tensor,
    prior_basis: torch.Tensor,
) -> torch.Tensor:
    """Compute ``1 - (1/r) ||U^T B_0^T||_F^2`` strictly in FP32."""

    if basis_u.ndim != 3:
        raise ValueError(f"basis_u must have shape [B, D, r], got {tuple(basis_u.shape)}")
    rank = int(basis_u.shape[2])
    if prior_basis.ndim != 2 or prior_basis.shape[0] != rank or prior_basis.shape[1] != basis_u.shape[1]:
        raise ValueError(
            f"prior_basis shape {tuple(prior_basis.shape)} does not match "
            f"basis_u shape {tuple(basis_u.shape)}"
        )
    with torch.autocast(device_type=basis_u.device.type, enabled=False):
        u_t = basis_u.float().transpose(-1, -2)
        b0_t = prior_basis.detach().float().transpose(0, 1)
        overlap = torch.matmul(u_t, b0_t)
        per_sample = 1.0 - (overlap * overlap).sum(dim=(-1, -2)) / float(rank)
        return per_sample.mean()


@dataclass(frozen=True)
class OrthoStrengthSchedule:
    """Deterministic linear ramp of orthogonal projection strength ``0 -> max_strength``.

    Matches :class:`~t2c_reid.jobs.siglip2_reid.BetaSchedule` stage-epoch
    semantics: with ``warmup_epochs > 0``, Stage-2 epoch 1 runs at ``0.0`` so
    ``RawVisualPrototypeBank`` populates and ``BasisMaker`` warms up with zero
    shock to the pretrained visual manifold; epoch ``warmup_epochs + 1`` onward
    enforces full ``max_strength`` (typically ``1.0`` for strict orthogonality).
    """

    max_strength: float = DEFAULT_ORTHO_MAX_STRENGTH
    warmup_epochs: int = DEFAULT_ORTHO_WARMUP_EPOCHS
    first_epoch: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_strength) or not 0.0 <= self.max_strength <= 1.0:
            raise ValueError("max_strength must be finite and in [0.0, 1.0]")
        if self.warmup_epochs < 0:
            raise ValueError("warmup_epochs must be non-negative")
        if self.first_epoch < 1:
            raise ValueError("first_epoch must be positive")

    def effective_strength(self, stage_epoch: int) -> float:
        if stage_epoch < 1:
            raise ValueError("stage_epoch must be positive")
        if self.warmup_epochs <= 0:
            return self.max_strength
        if stage_epoch <= 1:
            return 0.0
        return self.max_strength * min(1.0, (stage_epoch - 1) / self.warmup_epochs)

    def apply(self, model: Any, epoch: int) -> float:
        stage_epoch = epoch - self.first_epoch + 1
        strength = self.effective_strength(stage_epoch)
        retrieval = getattr(model, "retrieval_model", model)
        retrieval.ortho_strength = strength
        return strength


@dataclass(frozen=True)
class OrthoGeometryLossBreakdown:
    delta: torch.Tensor
    bio: torch.Tensor
    prior: torch.Tensor
    delta_coverage: torch.Tensor
    delta_weight: float
    bio_weight: float
    prior_weight: float

    @property
    def total(self) -> torch.Tensor:
        return (
            self.delta_weight * self.delta
            + self.bio_weight * self.bio
            + self.prior_weight * self.prior
        )


@dataclass
class _RawPairSnapshot:
    center: torch.Tensor
    initialized: torch.Tensor


@dataclass
class _RawIdentitySnapshot:
    center: torch.Tensor
    initialized: torch.Tensor


class RawVisualPrototypeBank(nn.Module):
    """Training-only FP32 ``(pid, camera)`` raw visual prototype bank for Delta supervision.

    Tracks pre-projection L2-normalized ``visual_raw`` prototypes independently
    of :class:`~t2c_reid.tfc.CameraAwareTFCBank`, enabling causal isolation of
    prototype-difference self-supervision even when ``tfc_weight == 0``. Never
    accessed during validation or inference.
    """

    def __init__(
        self,
        identity_counts: torch.Tensor,
        identity_camera_counts: torch.Tensor,
        feature_dim: int,
        head_momentum: float = DEFAULT_ORTHO_PROTO_MOMENTUM,
        tail_momentum: float = DEFAULT_ORTHO_PROTO_TAIL_MOMENTUM,
        class_balance_beta: float = DEFAULT_ORTHO_CLASS_BALANCE_BETA,
        delta_norm_min: float = DEFAULT_ORTHO_DELTA_NORM_MIN,
    ):
        super().__init__()
        counts, pair_counts = _validate_statistics(identity_counts, identity_camera_counts)
        num_train_ids = int(counts.shape[0])
        num_cameras = int(pair_counts.shape[1])
        if feature_dim < 2:
            raise ValueError("feature_dim must be >= 2")
        if not (
            math.isfinite(head_momentum)
            and math.isfinite(tail_momentum)
            and 0.0 <= head_momentum <= tail_momentum < 1.0
        ):
            raise ValueError("raw prototype momentum must satisfy 0 <= head <= tail < 1")
        if not math.isfinite(class_balance_beta) or not 0.0 <= class_balance_beta < 1.0:
            raise ValueError("class_balance_beta must satisfy 0 <= beta < 1")
        if not math.isfinite(delta_norm_min) or delta_norm_min <= 0.0:
            raise ValueError("delta_norm_min must be finite and positive")

        self.feature_dim = int(feature_dim)
        self.head_momentum = float(head_momentum)
        self.tail_momentum = float(tail_momentum)
        self.class_balance_beta = float(class_balance_beta)
        self.delta_norm_min = float(delta_norm_min)

        momenta = _identity_momenta(counts, head_momentum, tail_momentum)
        class_weights = _effective_number_weights(counts, class_balance_beta)
        self.register_buffer("identity_counts", counts)
        self.register_buffer("identity_camera_counts", pair_counts)
        self.register_buffer("identity_momenta", momenta)
        self.register_buffer("class_weights", class_weights)
        self.register_buffer(
            "raw_local_centers",
            torch.zeros((num_train_ids, num_cameras, feature_dim), dtype=torch.float32),
        )
        self.register_buffer(
            "raw_local_initialized",
            torch.zeros((num_train_ids, num_cameras), dtype=torch.bool),
        )
        self.register_buffer(
            "raw_global_centers",
            torch.zeros((num_train_ids, feature_dim), dtype=torch.float32),
        )
        self.register_buffer(
            "raw_global_initialized",
            torch.zeros((num_train_ids,), dtype=torch.bool),
        )

        self._window_active = False
        self._pair_snapshots: dict[tuple[int, int], _RawPairSnapshot] = {}
        self._identity_snapshots: dict[int, _RawIdentitySnapshot] = {}

    @property
    def num_train_ids(self) -> int:
        return int(self.identity_counts.shape[0])

    @property
    def num_cameras(self) -> int:
        return int(self.identity_camera_counts.shape[1])

    def begin_update_window(self) -> None:
        if self._window_active:
            raise RuntimeError("a raw prototype bank update window is already active")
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
            self.raw_local_centers[person_id, camera_id].copy_(snapshot.center)
            self.raw_local_initialized[person_id, camera_id].copy_(snapshot.initialized)
        for person_id, snapshot in self._identity_snapshots.items():
            self.raw_global_centers[person_id].copy_(snapshot.center)
            self.raw_global_initialized[person_id].copy_(snapshot.initialized)
        self._clear_update_window()

    @torch.no_grad()
    def update(
        self,
        visual_raw: torch.Tensor,
        person_ids: torch.Tensor,
        camera_ids: torch.Tensor,
    ) -> None:
        _validate_raw_batch(
            visual_raw,
            person_ids,
            camera_ids,
            self.num_train_ids,
            self.num_cameras,
            self.feature_dim,
        )
        if torch.any(self.identity_camera_counts[person_ids, camera_ids] <= 0):
            raise ValueError(
                "raw prototype batch contains a pid-camera pair absent from the training split"
            )
        with torch.autocast(device_type=visual_raw.device.type, enabled=False):
            visual = l2_normalize(visual_raw.detach().float())
            pairs = torch.stack((person_ids, camera_ids), dim=1)
            affected_ids: set[int] = set()
            for pair in torch.unique(pairs, dim=0):
                person_id = int(pair[0].item())
                camera_id = int(pair[1].item())
                self._snapshot_pair(person_id, camera_id)
                mask = (person_ids == person_id) & (camera_ids == camera_id)
                observation = l2_normalize(visual[mask].mean(dim=0, keepdim=True))[0]
                momentum = float(self.identity_momenta[person_id].item())
                if bool(self.raw_local_initialized[person_id, camera_id]):
                    updated = (
                        momentum * self.raw_local_centers[person_id, camera_id]
                        + (1.0 - momentum) * observation
                    )
                    self.raw_local_centers[person_id, camera_id] = l2_normalize(
                        updated.unsqueeze(0)
                    )[0]
                else:
                    self.raw_local_centers[person_id, camera_id] = observation
                    self.raw_local_initialized[person_id, camera_id] = True
                affected_ids.add(person_id)

            for person_id in affected_ids:
                self._snapshot_identity(person_id)
                cam_mask = self.raw_local_initialized[person_id]
                if bool(torch.any(cam_mask)):
                    mean_vec = (
                        self.raw_local_centers[person_id][cam_mask]
                        .float()
                        .mean(dim=0, keepdim=True)
                    )
                    self.raw_global_centers[person_id] = l2_normalize(mean_vec)[0]
                    self.raw_global_initialized[person_id] = True

    def geometry_loss(
        self,
        basis_u: torch.Tensor,
        person_ids: torch.Tensor,
        camera_ids: torch.Tensor,
        *,
        prior_basis: torch.Tensor,
        delta_weight: float = DEFAULT_ORTHO_DELTA_WEIGHT,
        bio_weight: float = DEFAULT_ORTHO_BIO_WEIGHT,
        prior_weight: float = DEFAULT_ORTHO_PRIOR_WEIGHT,
    ) -> OrthoGeometryLossBreakdown:
        """Compute FP32 ``(L_delta, L_bio, L_prior)`` from ``basis_u [B, D, r]``."""

        if basis_u.ndim != 3 or basis_u.shape[1] != self.feature_dim:
            raise ValueError(
                f"basis_u must have shape [B, {self.feature_dim}, r], got {tuple(basis_u.shape)}"
            )
        batch_size = int(basis_u.shape[0])
        if person_ids.shape != (batch_size,) or camera_ids.shape != (batch_size,):
            raise ValueError("person_ids and camera_ids must match basis_u batch size")
        for val, name in (
            (delta_weight, "delta_weight"),
            (bio_weight, "bio_weight"),
            (prior_weight, "prior_weight"),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

        with torch.autocast(device_type=basis_u.device.type, enabled=False):
            u = basis_u.float()
            u_t = u.transpose(-1, -2)
            sample_weights = self.class_weights[person_ids].float()
            zero = u.sum() * 0.0

            prior_loss = (
                subspace_prior_loss(u, prior_basis) if prior_weight > 0.0 else zero
            )

            # Bio orthogonality loss: ||U^T mu_y||_2^2 over identities with >= 2 cameras.
            cam_count = self.raw_local_initialized[person_ids].sum(dim=1)
            bio_valid = self.raw_global_initialized[person_ids] & (cam_count >= 2)
            bio_rows = torch.nonzero(bio_valid, as_tuple=False).squeeze(1)
            if bio_weight == 0.0 or bio_rows.numel() == 0:
                bio_loss = zero
            else:
                mu_bio = self.raw_global_centers[person_ids[bio_rows]].detach().float()
                proj_mu = torch.bmm(u_t[bio_rows], mu_bio.unsqueeze(-1)).squeeze(-1)
                bio_per_sample = (proj_mu * proj_mu).sum(dim=-1)
                bio_loss = _weighted_mean(bio_per_sample, sample_weights[bio_rows])

            # Cross-camera difference capture loss with Gram-Schmidt orthogonalization
            # against mu_y so Delta_tilde is strictly orthogonal to mu_y for all C >= 2.
            self_init = self.raw_local_initialized[person_ids, camera_ids]
            other_cam_mask = (
                torch.arange(self.num_cameras, device=u.device).unsqueeze(0)
                != camera_ids.unsqueeze(1)
            )
            pair_init = (
                self.raw_local_initialized[person_ids]
                & other_cam_mask
                & self_init.unsqueeze(1)
            )
            v_self = self.raw_local_centers[person_ids, camera_ids].detach().float()
            v_all = self.raw_local_centers[person_ids].detach().float()
            mu_all = self.raw_global_centers[person_ids].detach().float()

            delta_raw = v_self.unsqueeze(1) - v_all
            dot_mu = (delta_raw * mu_all.unsqueeze(1)).sum(dim=-1, keepdim=True)
            delta_perp = delta_raw - dot_mu * mu_all.unsqueeze(1)
            delta_norm = torch.linalg.vector_norm(delta_perp, dim=-1)

            valid_pair = (
                pair_init
                & self.raw_global_initialized[person_ids].unsqueeze(1)
                & (delta_norm >= self.delta_norm_min)
            )
            valid_counts = valid_pair.sum(dim=1)
            usable = valid_counts > 0
            delta_coverage = usable.float().mean().detach()

            if delta_weight == 0.0 or not bool(torch.any(usable)):
                delta_loss = zero
            else:
                rows = torch.nonzero(usable, as_tuple=False).squeeze(1)
                vp_rows = valid_pair[rows]
                delta_unit = delta_perp[rows] / delta_norm[rows].clamp_min(
                    self.delta_norm_min
                ).unsqueeze(-1)
                delta_unit = delta_unit * vp_rows.unsqueeze(-1).to(dtype=torch.float32)
                proj_delta = torch.bmm(delta_unit, u[rows])
                captured_sq = (proj_delta * proj_delta).sum(dim=-1)
                pair_losses = (1.0 - captured_sq) * vp_rows.to(dtype=torch.float32)
                per_sample_delta = pair_losses.sum(dim=1) / valid_counts[rows].float()
                delta_loss = _weighted_mean(per_sample_delta, sample_weights[rows])

        return OrthoGeometryLossBreakdown(
            delta=delta_loss,
            bio=bio_loss,
            prior=prior_loss,
            delta_coverage=delta_coverage,
            delta_weight=float(delta_weight),
            bio_weight=float(bio_weight),
            prior_weight=float(prior_weight),
        )

    @torch.no_grad()
    def spectral_covariances(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Compute unit-trace FP32 ``(Sigma_Delta, Sigma_mu, coverage)`` from all valid prototypes."""

        device = self.raw_local_centers.device
        zeros = torch.zeros(
            (self.feature_dim, self.feature_dim), device=device, dtype=torch.float32
        )
        if self.num_cameras < 2:
            return zeros, zeros, 0.0

        with torch.autocast(device_type=device.type, enabled=False):
            cam_counts = self.raw_local_initialized.sum(dim=1)
            valid_ids = self.raw_global_initialized & (cam_counts >= 2)
            if not bool(torch.any(valid_ids)):
                return zeros, zeros, 0.0

            coverage = float(valid_ids.float().mean().item())
            idx = torch.triu_indices(
                self.num_cameras, self.num_cameras, offset=1, device=device
            )
            c1, c2 = idx[0], idx[1]
            v_sel = self.raw_local_centers[valid_ids].float()
            init_sel = self.raw_local_initialized[valid_ids]
            mu_sel = l2_normalize(self.raw_global_centers[valid_ids].float())

            pair_init = init_sel[:, c1] & init_sel[:, c2]
            diff = v_sel[:, c1, :] - v_sel[:, c2, :]
            dot_mu = (diff * mu_sel.unsqueeze(1)).sum(dim=-1, keepdim=True)
            diff_perp = diff - dot_mu * mu_sel.unsqueeze(1)
            diff_norm = torch.linalg.vector_norm(diff_perp, dim=-1)
            pair_valid = pair_init & (diff_norm >= self.delta_norm_min)
            if not bool(torch.any(pair_valid)):
                return zeros, zeros, 0.0

            deltas = diff_perp[pair_valid] / diff_norm[pair_valid].unsqueeze(-1)
            delta_cov = torch.matmul(deltas.transpose(0, 1), deltas) / float(deltas.shape[0])
            delta_cov = (0.5 * (delta_cov + delta_cov.transpose(0, 1))).contiguous()

            bio_cov = torch.matmul(mu_sel.transpose(0, 1), mu_sel) / float(mu_sel.shape[0])
            bio_cov = (0.5 * (bio_cov + bio_cov.transpose(0, 1))).contiguous()
            return delta_cov, bio_cov, coverage

    def _snapshot_pair(self, person_id: int, camera_id: int) -> None:
        key = (person_id, camera_id)
        if not self._window_active or key in self._pair_snapshots:
            return
        self._pair_snapshots[key] = _RawPairSnapshot(
            center=self.raw_local_centers[person_id, camera_id].clone(),
            initialized=self.raw_local_initialized[person_id, camera_id].clone(),
        )

    def _snapshot_identity(self, person_id: int) -> None:
        if not self._window_active or person_id in self._identity_snapshots:
            return
        self._identity_snapshots[person_id] = _RawIdentitySnapshot(
            center=self.raw_global_centers[person_id].clone(),
            initialized=self.raw_global_initialized[person_id].clone(),
        )

    def _clear_update_window(self) -> None:
        self._window_active = False
        self._pair_snapshots.clear()
        self._identity_snapshots.clear()

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "version": 1,
            "feature_dim": self.feature_dim,
            "head_momentum": self.head_momentum,
            "tail_momentum": self.tail_momentum,
            "class_balance_beta": self.class_balance_beta,
            "delta_norm_min": self.delta_norm_min,
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        expected = self.get_extra_state()
        if state != expected:
            raise ValueError(
                f"incompatible RawVisualPrototypeBank state: checkpoint={state!r}, run={expected!r}"
            )


def _resolve_encoder_device(
    text_encoder: Any,
    device: torch.device | str | None,
) -> torch.device:
    if device is not None:
        return torch.device(device)
    if isinstance(text_encoder, nn.Module):
        param = next(text_encoder.parameters(), None)
        if param is not None:
            return param.device
    return torch.device("cpu")


def _validate_statistics(
    identity_counts: torch.Tensor,
    identity_camera_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if identity_counts.ndim != 1 or identity_counts.shape[0] < 1:
        raise ValueError("identity_counts must be a non-empty 1D tensor")
    if identity_camera_counts.ndim != 2 or identity_camera_counts.shape[0] != identity_counts.shape[0]:
        raise ValueError("identity_camera_counts must have shape [num_train_ids, num_cameras]")
    if identity_camera_counts.shape[1] < 1:
        raise ValueError("identity_camera_counts must have at least one camera column")
    counts = identity_counts.detach().to(dtype=torch.long)
    pair_counts = identity_camera_counts.detach().to(dtype=torch.long)
    if torch.any(counts < 1):
        raise ValueError("every training identity must have a positive sample count")
    if torch.any(pair_counts < 0):
        raise ValueError("identity_camera_counts must be non-negative")
    if not torch.equal(pair_counts.sum(dim=1), counts):
        raise ValueError("identity_camera_counts row sums must equal identity_counts")
    return counts, pair_counts


def _validate_raw_batch(
    visual_raw: torch.Tensor,
    person_ids: torch.Tensor,
    camera_ids: torch.Tensor,
    num_train_ids: int,
    num_cameras: int,
    feature_dim: int,
) -> None:
    if visual_raw.ndim != 2 or visual_raw.shape[1] != feature_dim:
        raise ValueError(
            f"visual_raw must have shape [B, {feature_dim}], got {tuple(visual_raw.shape)}"
        )
    batch_size = int(visual_raw.shape[0])
    if batch_size < 1:
        raise ValueError("batch must contain at least one sample")
    if person_ids.ndim != 1 or person_ids.shape[0] != batch_size or person_ids.dtype != torch.long:
        raise ValueError("person_ids must be a 1D torch.long tensor matching batch size")
    if camera_ids.ndim != 1 or camera_ids.shape[0] != batch_size or camera_ids.dtype != torch.long:
        raise ValueError("camera_ids must be a 1D torch.long tensor matching batch size")
    if torch.any(person_ids < 0) or torch.any(person_ids >= num_train_ids):
        raise ValueError(f"person_ids outside [0, {num_train_ids})")
    if torch.any(camera_ids < 0) or torch.any(camera_ids >= num_cameras):
        raise ValueError(f"camera_ids outside [0, {num_cameras})")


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


def _weighted_mean(losses: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (losses * weights).sum() / weights.sum().clamp_min(1e-12)
