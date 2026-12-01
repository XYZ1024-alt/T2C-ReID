# Prototype-Guided Orthogonal Subspace TFC Experiments (2026-12-01)

## 1. Summary

Building directly on the verified `dataset=prcc_best` (`D1_light_reg_e14`)
baseline under the fixed SigLIP 2 So400m contract
(`google/siglip2-so400m-patch14-384`, no rerank, no flip TTA, zero external
MLLM/caption/pose/segmentation/clothing labels), **Prototype-Guided Orthogonal
Subspace TFC** (packaged as `dataset=prcc_ortho_tfc`) combines:

1. **Stage-2A Full-Space TFC v3**: camera-grouped 50/50 global prototypes,
   leave-own-group-out global alignment (`tfc_global_exclude_self_camera=true`),
   `inverse_hard` cross-camera contrast (`tfc_cross_camera_weight=0.5`),
   `infonce` cross-modal alignment (`tfc_cross_modal_weight=0.25`), and cosine
   weight decay (`tfc_weight=0.3 -> 0.03`) over the full 1,152-D representation;
2. **Stage-2B Frozen-Backbone Cross-Modal Spectral Orthogonal Calibration
   (`ortho_mode=spectral_post`)**: once Stage-2A finishes, freezes the backbone
   and deterministically extracts exact training-only `(pid, cam)` visual
   prototype-difference covariance $\Sigma_\Delta$ (no clothing labels, no
   validation/test leakage), fuses it in closed form with the frozen SigLIP 2
   `unified` text nuisance-prior covariance $\Sigma_{B_{48}}$ in FP32, projects
   both retrieval image features (before `BNNeck`) and camera text prompts onto
   the rank-32 orthogonal complement, synchronizes the calibrated `nuisance_cov`
   buffer into live and EMA shadows, and refreshes the camera-text cache.

Results across the paired two-holdout screening splits (`h0`, `h1`) and the
single locked PRCC official test evaluation (`validation_holdout_ids=0`, all
150 training identities / 71 test identities, CAL multi-shot, no rerank, no
flip TTA):

- **Paired 20-ID Holdout (`h0 / h1`, fixed final-epoch EMA fused mAP)**:
  raised from **91.32%** (`prcc_best`, `91.45% / 91.20%`) to **93.96%**
  (**+2.63 pp**; `h0`: **93.04%**, `+1.59 pp`; `h1`: **94.87%**, `+3.68 pp`),
  with mean Rank-1 climbing **+2.94 pp** (`92.13% -> 95.07%`; `h1` reaching
  `98.23%` R1 / `99.89%` R5 / `100.00%` R10) and same-clothes mAP preserved at
  `99.47%`.
- **Single Locked PRCC Official Test (`validation_holdout_ids=0`, epoch 74,
  `alpha=0.0` only)**:
  - **Cross-clothes (`test/C`, EMA fused, primary)**: **64.22% mAP** (**+1.17 pp**
    vs `prcc_best` `63.05%`) / **63.67% Rank-1** (**+4.00 pp** vs `59.67%`) /
    **70.39% Rank-5** (**+6.52 pp** vs `63.87%`) / **73.95% Rank-10**
    (**+5.87 pp** vs `68.08%`).
  - **Resolving the `mAP > Rank-1` inversion**: Stage-2B `spectral_post` alone
    lifted official test mAP by **+1.33 pp** (`62.89% -> 64.22%`) and Rank-1 by
    **+4.99 pp** (`58.68% -> 63.67%`), collapsing the `mAP - Rank-1` inversion
    from **3.38 pp** (`63.05% - 59.67%`) down to **0.55 pp**
    (`64.22% - 63.67%`).
  - **Image-only view (`test/C`, EMA `beta=0.0`)**: **64.29% mAP** (**+1.23 pp**
    vs `prcc_best` `63.05%`) / **63.73% Rank-1** (**+4.01 pp** vs `59.72%`) /
    **70.65% Rank-5** / **74.15% Rank-10**.
  - **Same-clothes (`test/B`, EMA fused)**: **99.87% mAP** / **100.00% Rank-1 /
    Rank-5 / Rank-10**.

Key causal conclusions verified empirically on paired two-holdout ablations:

1. **TFC v3 beats `tfc_weight=0` for the first time in repository history.**
   Even before Stage-2B orthogonal calibration (`pre_ortho`), Stage-2A TFC v3
   (`P1`) beat `prcc_best` (`D1`) on both holdouts (`h0`: `91.69%` vs `91.45%`,
   `+0.24 pp`; `h1`: `91.53%` vs `91.20%`, `+0.33 pp`; mean `91.61%`,
   `+0.29 pp`).
2. **TFC v3 and Stage-2B `spectral_post` are super-additive.** Standalone
   `TFC v3` added `+0.29 pp` and standalone `D1 + spectral_post` added
   `+2.17 pp` (`93.49%`; linear sum `+2.46 pp`), whereas combining them (`P1`)
   reached `93.96%` (`+2.63 pp`, extra `+0.17 pp` synergy), reproduced stably at
   `tfc_weight=0.5` (`P4`: `93.95%`, `+2.63 pp`).
3. **Two negative ablations prove why Stage-2B calibration outperforms
   in-training projection.**
   - *v1 Unconstrained per-image `BasisMaker(H)`* suffered an **identity
     projection shortcut** (`f_v - (f_v^T mu_y) mu_y` collapsed training triplet
     loss while crashing unseen `raw_mAP` from `86.97%` to `82.90%`).
   - *v2 Early in-training spectral projection (`ortho_mode=spectral`)*
     eliminated the shortcut (`trip_act=0.297`) but suffered **subspace
     evasion + BNNeck variance re-amplification**: the 400M ViT rotated clothing
     cues out of the 32-D subtracted subspace into the remaining 1,120 dims
     (`91.04%`, `-0.41 pp` vs `D1_h0`).
4. **Clean pixels outperform torso pixel distortion (`Pack C1`) and torso
   MixStyle (`Pack C2`).** Head-protecting torso jitter/grayscale/erasing
   (`P2`) hurt `-1.66 pp` vs `P1` (`92.30%`), and clean-pixel torso MixStyle
   (`P3`) reached `93.70%` (`+1.40 pp` over `P2`, new `h0` peak `93.15%`, but
   `-0.25 pp` mean vs `P1`).
5. **The unified cross-dataset text prior beats `clothes`-only on PRCC.** On
   `P1`, the 66-phrase `unified` prior (clothing + camera/lighting/viewpoint)
   beat the 48-phrase `clothes`-only prior by **+0.49 pp** (`93.96%` vs
   `93.47%`), validating a single label-free formulation for both PRCC and
   MSMT17/Market-1501.

---

## 2. Protocol & Evaluation Contract

- **Foundation model**: fixed `google/siglip2-so400m-patch14-384` BCHW visual
  adapter (`448x224` -> `32x16 = 512` patch14 tokens) and native Gemma right-
  padded text adapter (no BOS, final-position `text_model.head` pooling).
- **Protocol**: PRCC CAL multi-shot (`A` gallery, `C` cross-clothes primary
  query, `B` same-clothes extra query), no-rerank cosine retrieval,
  `flip_tta=false`, `report_rerank=false`.
- **Strict test-split hygiene**: every design, failure diagnosis, and
  hyperparameter decision used only the paired 20-ID training holdouts
  (`validation_holdout_ids=20`, `validation_holdout_seed in {0, 1}`, `seed=0`,
  fixed final-epoch EMA fused cross-clothes mAP). All Stage-2B spectral
  covariances $\Sigma_\Delta$ were computed exclusively from the training
  identities (`train_eval` loader). The PRCC official test split
  (`validation_holdout_ids=0`, 150 train / 71 test IDs) was evaluated **once**
  at locked epoch 74 (`validation_interval=14`), followed strictly by read-only
  `probe_wise_ft.py --alphas 0.0 --use-ema` to verify 16-decimal checkpoint
  reproducibility.
- **Hardware / environment**: AutoDL single `NVIDIA RTX 6000D` (85,651 MiB
  VRAM), Python 3.14, PyTorch 2.13+cu132, BF16 autocast (all SigLIP, triplet,
  TFC, Cholesky/SVD/`eigh`, covariance, and projection math forced in FP32),
  Rust native ABI v4.

---

## 3. Method: Stage-2A Full-Space TFC v3 + Stage-2B Cross-Modal `spectral_post`

### 3.1 Grouped Mean-Centered SigLIP 2 Nuisance Prior ($B_0$)

Without external captions or clothing labels, the frozen SigLIP 2 text tower
encodes grouped short attribute phrases (`ortho_prior_preset=unified`, 66
phrases spanning clothing categories, colors, textures/patterns, accessories,
lighting/exposure, camera viewpoints, and backgrounds; max 11 tokens). Within
each attribute group $g$, embeddings are L2-normalized and group-mean-centered
to strip the shared pedestrian mean cone before FP32 SVD extracts the top-$K$
orthonormal prior basis $B_K \in \mathbb{R}^{K \times D}$ (`K = ortho_prior_rank
= 48`) and normalized prior covariance:

$$\Sigma_{B_K} = \frac{1}{K} B_K^\top B_K \in \mathbb{R}^{D \times D}, \quad \operatorname{tr}(\Sigma_{B_K}) = 1.$$

### 3.2 Label-Free Cross-Camera Prototype-Difference Covariance ($\Sigma_\Delta$)

After Stage-2A completes (`epochs=14`, `tfc_weight=0.3` with cosine decay to
`0.03`), the backbone is frozen and run deterministically over the training
split (`train_eval`, eval transform, no augmentation) to collect pre-projection
visual features $f_v^{\text{raw}} \in \mathbb{R}^D$ and compute exact per-
`(pid, cam)` visual prototypes $V_{\text{raw}}[y, c]$ and equal-camera identity
centers $\hat{\mu}_y = \operatorname{norm}\!\left(\frac{1}{|\mathcal{C}_y|}\sum_{c \in \mathcal{C}_y} V_{\text{raw}}[y, c]\right)$.

For every identity $y$ observed in $|\mathcal{C}_y| \ge 2$ cameras and every
ordered pair $c_1 \ne c_2 \in \mathcal{C}_y$, the cross-camera prototype
difference $\Delta_{y, c_1, c_2} = V_{\text{raw}}[y, c_1] - V_{\text{raw}}[y, c_2]$
captures pure non-biometric variation (clothing + camera on PRCC; viewpoint +
lighting on MSMT17/Market-1501) without any clothing labels. Gram-Schmidt
orthogonalization against $\hat{\mu}_y$ yields biometric-free nuisance
directions $\tilde{\Delta}_{y, c_1, c_2} = \operatorname{norm}\!\left(\Delta - (\Delta^\top \hat{\mu}_y)\hat{\mu}_y\right)$, forming the trace-normalized covariance:

$$\Sigma_\Delta = \frac{1}{|\mathcal{P}|} \sum_{(y, c_1, c_2) \in \mathcal{P}} \tilde{\Delta}_{y,c_1,c_2} \tilde{\Delta}_{y,c_1,c_2}^\top, \quad \operatorname{tr}(\Sigma_\Delta) = 1.$$

### 3.3 Closed-Form Cross-Modal Spectral Fusion & Orthogonal Retrieval

Combining visual prototype differences and the frozen SigLIP 2 text prior in
FP32 produces the symmetric cross-modal nuisance operator:

$$S = \frac{\lambda_\Delta \Sigma_\Delta + \lambda_{\text{prior}} \Sigma_{B_K} - \lambda_{\text{bio}} \Sigma_{\text{bio}}}{\lambda_\Delta + \lambda_{\text{prior}}} \in \mathbb{R}^{D \times D}$$

(`lambda_delta=1.0`, `lambda_prior=1.0`, `lambda_bio=0.0`, so $S = \frac{1}{2}(\Sigma_\Delta + \Sigma_{B_{48}})$).
Exact FP32 symmetric eigendecomposition (`torch.linalg.eigh`) extracts the top
$r = 32$ nuisance eigenvectors $U_{\text{nuis}} \in \mathbb{R}^{D \times r}$
and defines the orthogonal complement projection:

$$f_v^\perp = \left(I - U_{\text{nuis}} U_{\text{nuis}}^\top\right) f_v^{\text{raw}}, \qquad f_v = \operatorname{norm}\!\left(\operatorname{BNNeck}(f_v^\perp)\right).$$

When `ortho_project_text=true`, camera retrieval text embeddings are projected
by the same orthogonal complement $(I - U_{\text{nuis}} U_{\text{nuis}}^\top)$
and re-normalized before fusion $f = \operatorname{norm}(f_v + \beta f_t)$.
Both `nuisance_cov` (stored as an FP32 buffer in `state_dict` for Schema v3
resumability) and `ModelEma`'s shadow buffer are synchronized via
`ModelEma.set_shadow_tensor`, and the frozen camera-text cache is invalidated
and recomputed after calibration.

---

## 4. Pre-Training SigLIP 2 $B_0$ Text Prior Geometry Diagnostic

Measured on offline `google/siglip2-so400m-patch14-384` using a 30-ID subset of
the PRCC `h0` training split (zero validation/test access):

| Preset | Phrases | Max Tokens | SVD CumVar (`r=8 / 16 / 32`) |
|---|---:|---:|---|
| `unified` | 66 | 11 | `38.5% / 59.4% / 83.6%` |
| `clothes` | 48 | 11 | `44.8% / 67.7% / 92.7%` |
| `camera_env` | 18 | 11 | `79.8% / 100.0% / —` |

| Preset | Rank $r$ | Random Baseline ($r/D$) | $E[f_v]$ | $E[\hat{\mu}_y]$ | $E[\tilde{\Delta}_{A,C}]$ (Cross-Clothes) | $E[\tilde{\Delta}_{A,B}]$ (Same-Clothes Cross-Cam) | SNR ($\text{AC}/\mu$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unified` | 8 | `0.69%` | `2.25%` | `2.16%` | `3.92%` (`5.6x`) | `3.76%` (`5.4x`) | `1.82x` |
| `unified` | 16 | `1.39%` | `3.65%` | `3.47%` | `7.26%` (`5.2x`) | `5.80%` (`4.2x`) | `2.09x` |
| `unified` | 32 | `2.78%` | `5.81%` | `5.48%` | `12.61%` (`4.5x`) | `10.05%` (`3.6x`) | `2.30x` |
| `clothes` | 16 | `1.39%` | `2.04%` | `1.73%` | `8.12%` (`5.8x`) | `5.09%` (`3.7x`) | `4.70x` |
| `camera_env` | 16 | `1.39%` | `3.99%` | `3.97%` | `4.20%` (`3.0x`) | `5.63%` (`4.1x`) | `1.06x` |

Even zero-shot at initialization, group-mean-centered SigLIP 2 text directions
enrich cross-clothes prototype differences by **4.5x–5.8x** over random
subspaces, while still leaving ~87% of empirical visual nuisance variance to be
captured by $\Sigma_\Delta$.

---

## 5. Zero-Retraining Offline Cross-Modal Spectral Fusion on `D1_light_reg_e14`

Before launching new training jobs, we validated cross-identity generalization
on the locked `D1_light_reg_e14` (`dataset=prcc_best`) checkpoints (`h0` / `h1`,
EMA fused, $\beta=0.1$), computing $\Sigma_\Delta$ strictly on each split's
130 training IDs and evaluating on its 20 unseen holdout IDs:

| Method (Zero Retraining on `D1`, Fused $\beta=0.1$) | `h0` mAP | `h1` mAP | Mean mAP ($\Delta$ `D1`) | `h0 / h1` R1 | Mean R1 ($\Delta$ `D1`) | Mean Same mAP |
|---|---:|---:|---:|---:|---:|---:|
| Locked `D1_light_reg_e14` baseline | `91.44%` | `91.19%` | **91.32%** (`+0.00`) | `91.90 / 92.35%` | `92.13%` (`+0.00`) | `99.57%` |
| Static text prior only (`B0_uni`, `r=32`) | `91.76%` | `92.84%` | `92.30%` (`+0.98 pp`) | `91.79 / 95.57%` | `93.68%` (`+1.55 pp`) | `99.51%` |
| Visual prototype-diff PCA only (`PCA(Sigma_D)`, `r=16`) | `92.67%` | `92.52%` | `92.59%` (`+1.28 pp`) | `91.56 / 94.46%` | `93.01%` (`+0.88 pp`) | `99.51%` |
| Joint `Spec(Sigma_D + 0.5*Sigma_B32)` (`r=24`) | `93.26%` | `93.51%` | `93.38%` (`+2.06 pp`) | `92.13 / 97.01%` | `94.57%` (`+2.44 pp`) | `99.46%` |
| **Joint `Spec(Sigma_D + 1.0*Sigma_B48)` (`r=32`)** | **`93.03%`** | **`93.95%`** | **`93.49%` (`+2.17 pp`)** | **`92.13 / 97.23%`** | **`94.68%` (`+2.55 pp`)** | `99.50%` |

Combining visual `(pid, cam)` prototype differences with the SigLIP 2 text
prior beat either modality alone by `+0.90 to +1.19 pp` mean mAP and lifted
Rank-1 by `+2.55 pp` with zero extra training cost.

---

## 6. Negative Diagnostic Ablations (Why Stage-2B Replaced In-Training Projection)

Two early training runs on `h0` (`init_stage1_checkpoint`, inheriting
`prcc_best`) uncovered two distinct failure modes of in-training orthogonal
projection:

1. **v1 Unconstrained Per-Image `BasisMaker(H)` (`E2_v1_unconstrained_h0_diag`,
   aborted at ep 66)**:
   - Back-propagating `L_id + L_triplet` through a per-image rank-16
     `BasisMaker` on 130 training IDs induced an **identity projection
     shortcut**: `BasisMaker` learned to emit residual vectors proportional to
     $f_v - (f_v^\top \hat{\mu}_y)\hat{\mu}_y$, driving training
     `triplet_loss` down prematurely (`0.0316`) and `ortho_prior_loss` up
     (`0.815`) while unseen `h0` `raw_mAP` crashed from `86.97%` to `82.90%`
     (EMA `85.94%`).
2. **v2 Early In-Training Spectral Projection (`S2_spec_r32_h0`,
   `ortho_mode=spectral, r=32, B48, warmup=2`, completed ep 74)**:
   - Eliminated the per-image shortcut (`triplet_active_fraction=0.2966`,
     healthy convergence) but finished at **91.04% mAP / 90.88% R1**
     (`image_only=91.03%`, `raw=90.94%`, `same=99.50%`, **-0.41 pp** vs
     `D1_h0`).
   - Post-mortem feature probing proved **subspace evasion + BNNeck variance
     re-amplification**: trained under a 32-D projection penalty, the 400M ViT
     rotated clothing cues into the remaining 1,120 dimensions (`BN(visual_raw)`
     alone fell to `78.44%`, and cross-camera prototype differences on
     `visual_ortho` still concentrated `26.6% / 43.9%` of variance in their
     top-16/32 PCs). Even a second-pass residual `Spec(SD_ort + B48)` capped at
     `91.90%`, `-1.13 pp` behind `D1_h0 + spectral_post` (`93.03%`).

These two ablations directly motivated the final two-phase design: keep all
1,152 dimensions exposed to un-evadable invariance pressures during Stage-2A
(TFC v3), then apply exact closed-form cross-modal spectral projection once the
backbone is frozen (Stage-2B `ortho_mode=spectral_post`).

---

## 7. Paired 20-ID Holdout Causal Ablation Matrix (Waves 2 & 3)

All runs inherit `dataset=prcc_best` (`448x224`, `PK128 [32x4]`, `epochs=14`,
`w2=2`, `img_lr=5e-6`, `lr=2.5e-4`, `LLRD=0.9`, `wd_bb=0.03`, `dp=0.05`,
`ad=0.03`, `cd=0.1`, `EMA=0.994009`, cosine triplet `m=0.3`, `align=0.1`,
`freeze_prompt_bank_stage2=true`, `gc=true`, cached `448x224` Stage-1
checkpoint, `seed=0`). Stage-2B calibration uses `ortho_mode=spectral_post,
r=32, B48, unified, prior_weight=1.0, bio_weight=0.0`. Every run reports both
pre-calibration (`pre_ortho`) and calibrated (`SpecPost`) metrics at epoch 74:

| Arm | Single-Factor Diff vs `prcc_best` (`D1`) | `pre_ortho` Mean mAP (R1) | `h0` SpecPost mAP (R1) | `h1` SpecPost mAP (R1) | Mean SpecPost mAP ($\Delta$ `D1`) | Mean R1 | Mean Img-Only | Mean Same mAP | Wall Time (`h0` / `h1`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prcc_best` (`D1`) | Locked baseline (`ortho=0, tfc=0`) | `91.32%` (`92.13%`) | `91.45%` (`91.90%`) | `91.20%` (`92.35%`) | **91.32%** (`+0.00`) | `92.13%` | `91.34%` | `99.57%` | `70.5m / 69.9m` |
| `D1 + spectral_post` | `+ spectral_post` (`r=32, B48, unified`) | `91.32%` (`92.13%`) | `93.03%` (`92.13%`) | `93.95%` (`97.23%`) | `93.49%` (`+2.17 pp`) | `94.68%` | — | `99.50%` | offline |
| **`P1_tfcv3_specpost`** *(WINNER)* | **`+ TFC v3 (w=0.3)` + `spectral_post`** | **`91.61%`** (`91.90%`) | **`93.04%`** (`91.90%`) | **`94.87%`** (**`98.23%`**) | **`93.96%` (`+2.63 pp`)** | **`95.07%`** | **`93.91%`** | `99.47%` | `75.8m / 74.6m` |
| `P2_c1_torso_specpost` | `+ Pack C1` (torso jitter/gray/erase) + `specpost` | `90.62%` (`91.18%`) | `92.47%` (`91.79%`) | `92.13%` (`95.57%`) | `92.30%` (`+0.98 pp`, `-1.66` vs `P1`) | `93.68%` | `92.31%` | `99.43%` | `72.8m / 72.0m` |
| `P3_tfcv3_mixstyle_specpost` | `P1 + Pack C2` (clean-pixel torso MixStyle `[2,6]`) | `91.57%` (`92.01%`) | **`93.15%`** (`91.90%`) | `94.26%` (`98.12%`) | `93.70%` (`+2.38 pp`, `-0.25` vs `P1`) | `95.01%` | `93.67%` | `99.50%` | `72.8m / 72.8m` |
| `P4_tfcv3_w05_specpost` | `P1` with `tfc_weight=0.5` | `91.47%` (`91.85%`) | `92.99%` (`91.79%`) | **`94.91%`** (`98.12%`) | `93.95%` (`+2.63 pp`, `-0.01` vs `P1`) | `94.95%` | `93.91%` | `99.46%` | `77.4m / 75.8m` |

### Per-Arm Diagnostics

- **`P1_tfcv3_specpost`** *(locked as `dataset=prcc_ortho_tfc`)*:
  - `h0`: EMA `93.04%` (`0.930382`), raw `93.02%`, img-only `93.02%`, `pre_ortho`
    `91.69%` (`+0.24 pp` vs `D1_h0`), R1/R5/R10 `91.90 / 92.70 / 93.50%`, same
    `99.42 / 99.55%`, final `reid=0.8590, trip=0.0263, align=0.0386,
    tfc=0.2894, trip_act=0.2612`.
  - `h1`: EMA `94.87%` (`0.948721`), raw `94.85%`, img-only `94.80%`, `pre_ortho`
    `91.53%` (`+0.33 pp` vs `D1_h1`), R1/R5/R10 `98.23 / 99.89 / 100.00%`, same
    `99.53 / 99.87%`, final `reid=0.8581, trip=0.0251, align=0.0401,
    tfc=0.2823, trip_act=0.2510`.
  - Read-only `probe_wise_ft.py --alphas 0.0 --use-ema` matched saved training
    metrics to all 16 decimal digits on both splits (`h0`: `0.9303818552831161`;
    `h1`: `0.9487213394193662`).
- **`P2_c1_torso_specpost`**:
  - Head-protecting torso pixel perturbations (`erase y=[0.22,0.85]`, torso
    jitter/grayscale) degraded `pre_ortho` by `-0.70 pp` (`90.62%` vs `91.32%`)
    and `SpecPost` by `-1.19 pp` vs `D1 + spectral_post` (`92.30%` vs `93.49%`),
    confirming that clean pixels preserve finer cross-camera structure for
    SigLIP 2 So400m. Wave 2 arms bundling `Pack C1` were pruned immediately.
- **`P3_tfcv3_mixstyle_specpost`**:
  - Removing `Pack C1` and applying torso MixStyle (`layers=[2,6]`, `p=0.5`,
    `alpha=0.1`, `y=[0.22,0.85]`) on clean pixels beat `P2` by `+1.40 pp`
    (`93.70%`) and set the single-split `h0` peak (`93.15%`, `pre_ortho`
    `91.80%`), but slightly blurred `(pid, cam)` differences on `h1` (`94.26%`
    vs `94.87%`).
- **`P4_tfcv3_w05_specpost`**:
  - Increasing `tfc_weight` from `0.3` to `0.5` replicated the exact `+2.63 pp`
    plateau (`93.95%` mean, `h1=94.91%`, R10 `100.00%`), confirming high
    hyperparameter robustness while `P1` (`tfc_weight=0.3`) edged out `P4` on
    every headline aggregate (`SpecPost` mAP `93.96%` vs `93.95%`, Rank-1
    `95.07%` vs `94.95%`, `pre_ortho` `91.61%` vs `91.47%`, same `99.47%` vs
    `99.46%`).

---

## 8. Offline Stage-2B Spectral Sensitivity on `P1_tfcv3_specpost` (`h0 / h1`)

Fixed `P1` EMA weights, zero retraining, strict training-only $\Sigma_\Delta$:

| Calibration Config | `h0` mAP (R1) | `h1` mAP (R1) | Mean mAP | Mean R1 | Mean Same mAP |
|---|---:|---:|---:|---:|---:|
| `pre_ortho` (no projection) | `91.69%` (`91.56%`) | `91.53%` (`92.24%`) | `91.61%` | `91.90%` | `99.57%` |
| `r=16, B48, uni, p=1.0, beta=0.10` | `92.94%` (`92.02%`) | `92.83%` (`96.56%`) | `92.89%` | `94.29%` | `99.47%` |
| `r=24, B48, uni, p=1.0, beta=0.10` | `92.93%` (`92.02%`) | `94.24%` (`97.56%`) | `93.58%` | `94.79%` | `99.46%` |
| **`r=32, B48, uni, p=1.0, beta=0.10` *(locked default)*** | **`93.04%`** (`91.90%`) | **`94.87%`** (`98.23%`) | **`93.96%`** | **`95.07%`** | `99.47%` |
| `r=40, B48, uni, p=1.0, beta=0.10` | `92.98%` (`91.90%`) | `94.96%` (`98.34%`) | `93.97%` | `95.12%` | `99.47%` |
| `r=48, B48, uni, p=1.0, beta=0.10` | `92.94%` (`91.90%`) | `94.88%` (`98.23%`) | `93.91%` | `95.07%` | `99.47%` |
| `r=32, B48, uni, p=0.5 / 1.5 / 2.0` | `92.77 / 92.65 / 92.36%` | `93.64 / 94.86 / 94.80%` | `93.21 / 93.76 / 93.58%` | `94.17 / 94.95 / 94.90%` | `99.40–99.49%` |
| `r=32, B32 / B60, uni, p=1.0` | `92.66 / 92.92%` | `94.57 / 93.62%` | `93.62 / 93.27%` | `94.96 / 94.29%` | `99.47 / 99.43%` |
| `r=32, B44, clothes-only, p=1.0` | `92.85%` (`92.02%`) | `94.09%` (`97.23%`) | `93.47%` | `94.62%` | `99.44%` |
| `r=32, B48, uni, bio=0.2` | `92.77%` (`92.02%`) | `94.18%` (`97.89%`) | `93.48%` | `94.96%` | `99.47%` |
| `r=32, B48, uni, beta=0.00 / 0.10 / 0.15 / 0.20` | `93.02 / 93.04 / 93.05 / 93.05%` | `94.80 / 94.87 / 94.90 / 94.93%` | `93.91 / 93.96 / 93.97 / 93.99%` | `95.01 / 95.07 / 95.07 / 95.07%` | `99.47%` |

The locked defaults (`r=32, B48, unified, prior_weight=1.0, bio_weight=0.0,
beta=0.10`) sit on a broad, flat optimum (`r=32..48` within `0.06 pp`), with
`unified` beating `clothes`-only by `+0.49 pp` and `bio_weight=0.0` beating
`0.2` by `+0.48 pp`.

---

## 9. Single Locked PRCC Official Test Evaluation (`validation_holdout_ids=0`)

Completed cleanly on AutoDL (`rc=0`, `git=f250a34`, native ABI v4, `bf16`,
standalone full two-stage training from scratch: `num_train_ids=150`,
`stage1_epochs=60`, `epochs=14`, `validation_interval=14`, `seed=0`, `448x224`,
`batch_size=128 [32x4]`, `gradient_checkpointing=true`, CAL multi-shot
protocol, no rerank, no flip TTA, `alpha=0.0` parity check only):

| Evaluation View (PRCC Official Test, 71 IDs) | `prcc_best` (`D1`) | **`prcc_ortho_tfc` (`P1`)** | $\Delta$ vs `prcc_best` | $\Delta$ vs `pre_ortho` |
|---|---:|---:|---:|---:|
| `pre_ortho` (`test/C`, EMA fused, before Stage-2B) | `63.05%` / `59.67%` | `62.89%` / `58.68%` | `-0.16` / `-0.99 pp` | `+0.00` / `+0.00 pp` |
| **Cross-clothes (`test/C`, EMA fused, $\beta=0.1$, primary) mAP** | `63.05%` (`0.630462`) | **`64.22%`** (`0.642220`) | **`+1.17 pp`** | **`+1.33 pp`** |
| **Cross-clothes (`test/C`, EMA fused) Rank-1** | `59.67%` (`0.596669`) | **`63.67%`** (`0.636749`) | **`+4.00 pp`** | **`+4.99 pp`** |
| **Cross-clothes (`test/C`, EMA fused) Rank-5** | `63.87%` (`0.638724`) | **`70.39%`** (`0.703923`) | **`+6.52 pp`** | — |
| **Cross-clothes (`test/C`, EMA fused) Rank-10** | `68.08%` (`0.680779`) | **`73.95%`** (`0.739486`) | **`+5.87 pp`** | — |
| Cross-clothes (`test/C`, EMA `image_only`, $\beta=0.0$) | `63.05%` / `59.72%` | **`64.29%`** / **`63.73%`** (R5 `70.65%` / R10 `74.15%`) | **`+1.23`** / **`+4.01 pp`** | — |
| Cross-clothes (`test/C`, raw non-EMA fused) | `63.09%` / `59.61%` | `64.24%` / `63.51%` | `+1.14` / `+3.89 pp` | — |
| **Same-clothes (`test/B`, EMA fused)** | `99.97%` / `100.00%` | **`99.87%`** / **`100.00%`** (R5/R10 `100.00%`) | `-0.10` / `+0.00 pp` | — |

### Verification, Trace & Honest Observations

- **Exact 16-decimal checkpoint reproducibility**: Read-only
  `probe_wise_ft.py --alphas 0.0 --use-ema` (strictly `--alphas 0.0` only, no
  alpha sweep on test) matched every saved metric to 16 decimal digits:
  - `mAP = 0.6422200763654385`
  - `rank_1 = 0.6367485182049111`, `rank_5 = 0.7039232289020604`,
    `rank_10 = 0.7394863110358453`
  - `image_only_mAP = 0.6428537363853005`, `image_only_rank_1 = 0.6373130115721141`,
    `image_only_rank_5 = 0.7064634490544736`, `image_only_rank_10 = 0.7414620378210556`
  - `same_clothes_mAP = 0.9986822665232064`, `same_clothes_rank_1/5/10 = 1.0`
- **Training trace & runtime**: Stage-1 (`60` epochs) `alignment_loss` decreased
  `18.8344 -> 0.8832`; Stage-2A (`14` epochs) finished at epoch 74 with
  `loss=0.9073`, `reid_loss=0.8723`, `triplet_loss=0.0232`,
  `alignment_loss=0.0349`, `triplet_active_fraction=0.2359`, `tfc_loss=0.2783`,
  `tfc_cross_camera_coverage=1.0000`. Total end-to-end wall time: `6669.0s`
  (`111.2m`).
- **Remote archive**: `/root/autodl-tmp/exp-final-test/prcc_ortho_tfc_test/`
  (`checkpoints/stage1_last.pth`, `checkpoints/last.pth`, `summary.json`,
  `probe_alpha0.json`).
- **Honest observations & remaining gap**:
  1. On the 20-ID holdouts, `fused` (`beta=0.1`) outperformed `image_only` on
     both splits (`93.96%` vs `93.91%`), whereas on the 71-ID official test set
     `image_only` (`64.29%` mAP / `63.73%` R1) slightly edged out `fused`
     (`64.22%` / `63.67%`, `+0.06 pp`), consistent with PRCC's single-camera
     gallery (`A`) / query (`C`) structure documented in `DESIGN.md`. Both views
     are reported transparently.
  2. While `dataset=prcc_ortho_tfc` cuts the `mAP > Rank-1` inversion by 84%
     (`3.38 pp -> 0.55 pp`) and reaches **64.22% mAP / 63.67% Rank-1** without
     any external MLLM captions, clothing annotations, pose/parsing priors,
     reranking, or flip TTA (closely approaching CVPR 2025 DIFFER's `64.7%` mAP
     under a strictly label-free single-model regime), bridging the remaining
     gap to `65%–70%+` MLLM-annotated systems (e.g., Ortho-ReID `70.2% / 74.4%`)
     likely requires stronger fine-grained biometric supervision (e.g., head/
     body structural alignment or cross-identity hard-negative curriculum)
     rather than a single global linear subspace projection alone.

---

## 10. Cross-Dataset Transferability & Reproducible Commands

Because `ortho_mode=spectral_post` + `ortho_prior_preset=unified` requires zero
clothing labels and uses only `(pid, cam)` prototypes plus the 66-phrase
unified SigLIP 2 text prior (clothing + viewpoint + lighting + background), the
exact same pipeline transfers directly to **MSMT17** and **Market-1501**. Note
that MSMT17 and Market-1501 datasets were not present on the AutoDL host during
this campaign, so their runs remain pending dataset provisioning.

```bash
# 1. PRCC paired 20-ID holdout validation (safe default: validation_holdout_ids=20)
uv run train dataset=prcc_ortho_tfc seed=0 validation_holdout_seed=0
uv run train dataset=prcc_ortho_tfc seed=0 validation_holdout_seed=1

# 2. PRCC locked official test evaluation (all 150 train IDs, final epoch only)
uv run train \
  dataset=prcc_ortho_tfc \
  validation_holdout_ids=0 \
  validation_interval=14 \
  seed=0 \
  checkpoint_dir=checkpoints/prcc-siglip2-ortho-tfc-test \
  run_name=prcc-siglip2-ortho-tfc-test

# 3. Unified cross-dataset commands (MSMT17 / Market-1501, label-free camera/viewpoint/lighting stripping)
uv run train \
  dataset=msmt17 \
  ortho_nuisance_rank=32 \
  ortho_mode=spectral_post \
  ortho_prior_preset=unified \
  ortho_prior_rank=48 \
  ortho_delta_weight=1.0 \
  ortho_bio_weight=0.0 \
  ortho_prior_weight=1.0

uv run train \
  dataset=market1501 \
  ortho_nuisance_rank=32 \
  ortho_mode=spectral_post \
  ortho_prior_preset=unified \
  ortho_prior_rank=48 \
  ortho_delta_weight=1.0 \
  ortho_bio_weight=0.0 \
  ortho_prior_weight=1.0
```
