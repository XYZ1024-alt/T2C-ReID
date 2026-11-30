# PRCC mAP Improvement Experiments (2026-11-30)

## 1. Summary

Under the fixed SigLIP 2 So400m contract (`google/siglip2-so400m-patch14-384`,
no rerank, no flip TTA), light stochastic regularization of the vision trunk on
the `448x224` PK128 recipe (**`D1_light_reg_e14`**, packaged as
`dataset=prcc_best`) raised paired two-holdout PRCC cross-clothes EMA mAP from
**89.39%** (`pk128` baseline) to **91.32%** (**+1.93 pp**), lifting both
ID-disjoint 20-identity holdout splits above 91% (`h0`: **91.45%**, `+0.24 pp`;
`h1`: **91.20%**, `+3.63 pp`). In the single locked full-train evaluation on
the PRCC official test split (`validation_holdout_ids=0`, all 150 training
identities, evaluated strictly at final epoch 74 with `alpha=0.0`), the recipe
achieved **63.05% mAP / 59.67% Rank-1** on cross-clothes (`test/C`, EMA fused)
and **99.97% mAP / 100.00% Rank-1** on same-clothes (`test/B`, EMA fused).

Key conclusions supported by paired two-holdout (`validation_holdout_seed=0`
and `validation_holdout_seed=1`) ablations:

1. **Stochastic vision-trunk regularization drives the gain.** Combining light
   DropPath (`vision_drop_path_rate=0.05`), vision attention dropout
   (`vision_attention_dropout=0.03`), post-BNNeck classifier dropout
   (`classifier_dropout=0.1`), stronger backbone weight decay
   (`backbone_weight_decay=0.03`), shorter Stage-2 warmup
   (`stage2_warmup_epochs=2`), slightly higher LR (`image_encoder_lr=5e-6`,
   `lr=2.5e-4`), and a 14-epoch Stage-2 schedule (`epochs=14`) keeps
   `triplet_active_fraction` healthy (`~0.31` vs `0.06-0.08` unregularized) and
   prevents outfit memorization without under-converging.
2. **DropPath accounts for ~92% of the improvement.** Removing attention
   dropout (`D3_droppath_only_e14`, `dp=0.08, ad=0.0`) replicated the exact `h1`
   jump (`91.19%` vs `91.20%`) and reached `91.17%` mean (`+1.78 pp`), while
   weight-space L2-SP alone (`D4_l2sp20_e12`, `dp=0.0, ad=0.0`) failed to
   prevent outfit collapse (`trip_act=0.068`, `88.85%`, `-0.54 pp`).
3. **Stage-1 SigLIP text-anchor alignment is load-bearing at `0.1`.** Removing
   Stage-1 alignment (`E1_pure_s2_448`, `alignment_weight=0.0`) dropped
   `-0.84 pp` mean EMA mAP, and doubling it (`C5_anchor_02`,
   `alignment_weight=0.2`) dropped `-0.62 pp`.
4. **Offline WiSE-FT does not improve the regularized winner.** Probing
   `D1_light_reg_e14` across `alpha in {0.00, 0.05, 0.10, 0.15, 0.20}` confirmed
   `alpha=0.00` (standard EMA checkpoint, no weight blending) is optimal.
5. **Test-split hygiene preserved.** Every selection and ablation decision used
   only the training-identity holdouts (`validation_holdout_ids=20`). The PRCC
   official test split (`validation_holdout_ids=0`, all 150 training identities)
   was evaluated once at the locked final epoch (`validation_interval=14`,
   `alpha=0.0` only), with zero test-set tuning.

## 2. Protocol & Evaluation Contract

- **Foundation model**: `google/siglip2-so400m-patch14-384` (fixed BCHW path).
- **Protocol**: PRCC CAL multi-shot (`A` gallery, `C` cross-clothes primary
  query, `B` same-clothes extra query), no-rerank cosine retrieval,
  `flip_tta=false`, `report_rerank=false`.
- **Model selection**: Paired 20-ID holdouts (`validation_holdout_ids=20`) with
  `validation_holdout_seed=0` (`h0`) and `validation_holdout_seed=1` (`h1`),
  training seed `seed=0`. Primary comparison is fixed final-epoch EMA fused
  cross-clothes mAP; process peaks, `raw_mAP`, `image_only_mAP`, Rank-1/5/10,
  and `same_clothes` metrics are reported separately.
- **Hardware / environment**: AutoDL single `RTX 6000D` (85,651 MiB VRAM),
  Python 3.14, PyTorch 2.13+cu132, BF16 autocast, Rust native data/eval backend.

## 3. Baseline Reference (Oct 13-18 Archive Digest)

Prior fixed-epoch (`60+10`, ep=70) PRCC 20-ID holdout results from the
read-only `/root/autodl-fs` archive established `pk128` as the baseline before
this campaign:

- **Prior PK64 no-TFC baseline** (`448x224, P=16xK=4, lr=1e-4, img_lr=2e-6,
  LLRD=0.9, EMA=0.997, cosine triplet, 60+10`):
  - `s0/h0`: **90.53%** (`90.5293%`, raw `90.57%`, R1 `91.11%`, same `99.52%`)
  - `s1/h0`: **89.76%** (`89.7636%`, raw `90.00%`, R1 `90.76%`, same `99.45%`)
  - `s0/h1`: **86.90%** (`86.8992%`, raw `86.89%`, R1 `89.47%`, same `99.75%`)

| Archive Variant | Config Diff vs PK64 Baseline | Split | Final EMA mAP | Delta EMA (pp) | Raw / Img-only / R1 |
|---|---|---|---:|---:|---|
| `camera-pk` | `camera_balanced_sampling=true` (PK64) | `s0/h0` | 90.83% | +0.30 | 90.82% / 90.84% / 91.56% |
| `resolution532` | `532x266` (722 patches, PK64) | `s0/h0` | 90.92% | +0.39 | 91.01% / 90.92% / 91.56% |
| `aspect560` | `560x182` (PK64) | `s0/h0` | 90.27% | -0.26 | 90.36% / 90.25% / 91.11% |
| **`pk128`** *(baseline)* | **`batch_size=128 (32x4), lr=2e-4, img_lr=4e-6, ema=0.994009, 448x224, tfc=0`** | **`s0/h0`** | **91.21%** | **+0.68** | 91.08% / 91.20% / 91.68% (same 99.54%) |
| **`pk128`** *(baseline)* | same | **`s1/h0`** | **90.12%** | **+0.36** | 90.19% / 90.19% / 90.99% (same 99.53%) |
| **`pk128`** *(baseline)* | same | **`s0/h1`** | **87.56%** | **+0.66** | 87.60% / 87.48% / 88.91% (same 99.82%) |
| `pk128-camera` | `pk128 + camera_balanced_sampling=true` | `s0/h0` | 91.11% | -0.10 vs `pk128` | 91.12% / 91.09% / 91.68% |

All five archive TFC screening arms (`tfc-centers-cross-camera-visual` 90.45%
on PK64; `tfc-mass` 91.14%, `tfc-per-camera` 91.21%, `tfc-fixed-teacher`
91.02%, `tfc-text-relational` 90.91% on PK128 `s0/h0`) failed to beat the
no-TFC baseline, so all new PRCC experiments kept `tfc_weight=0.0`.

Across the two paired holdouts (`s0/h0` and `s0/h1`), the `pk128` reference
mean is **89.39%** EMA mAP (**89.34%** raw mAP).

## 4. Phase A/B: Alignment Ablation (`E1`) and High Resolution (`B1`)

| Arm | Config Summary | `h0` EMA (Delta `pk128`) | `h1` EMA (Delta `pk128`) | Mean EMA (Delta `pk128`) | Mean Raw (Delta `pk128`) | `h0` / `h1` R1 | `h0` / `h1` Same mAP | Wall Time (`h0` / `h1`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pk128` *(baseline)* | `448x224, ep=10, align=0.1, fused` | 91.21% (`+0.00`) | 87.56% (`+0.00`) | 89.39% (`+0.00`) | 89.34% (`+0.00`) | 91.68 / 88.91% | 99.54 / 99.82% | — |
| `E1_pure_s2_448` | `stage1_epochs=0, align=0.0, beta=0.0, image_only` | 90.78% (`-0.43`) | 86.30% (`-1.26`) | 88.54% (`-0.84`) | 88.57% (`-0.77`) | 91.22 / 89.47% | 99.48 / 99.73% | 47.6m / 47.3m |
| `B1_532_pk128` | `532x266 (722 patches), ep=10, align=0.1` | 91.02% (`-0.19`) | 86.32% (`-1.25`) | 88.67% (`-0.72`) | 88.79% (`-0.55`) | 91.56 / 88.25% | 99.46 / 99.81% | 95.2m / 94.8m |

- **`E1_pure_s2_448` diagnostics**:
  - `h0`: raw `90.78%` (peak ep 6 `90.83%`), EMA peak ep 8 `90.93%`, R5/R10
    `91.90 / 92.02%`, same R1 `99.70%`, final `trip_act=0.076`.
  - `h1`: raw `86.37%` (peak ep 4 `86.77%`), EMA peak ep 9 `86.39%`, R5/R10
    `95.23 / 96.34%`, same R1 `99.73%`, final `trip_act=0.075`.
  - Dropping Stage-1 text anchors hurt even the image-only representation
    (`pk128` image-only was `91.20% / 87.48%` vs `E1` `90.78% / 86.30%`).
- **`B1_532_pk128` diagnostics**:
  - `h0`: raw `91.03%`, img-only `91.02%`, R5/R10 `91.90 / 91.90%`, same R1
    `99.55%`.
  - `h1`: raw `86.55%` (peaked ep 65 `87.10%` then overfit to `85.58%` before
    recovering to `86.55%`), img-only `86.20%`, R5/R10 `91.91 / 93.79%`, same
    R1 `99.73%`, final `trip_act=0.074`.
  - Upsampling PRCC crops to `532x266` under `pk128` hurt both holdouts and
    added ~1.43x compute cost. All subsequent arms rebased on `448x224` with
    cached `stage1_last.pth` via `init_stage1_checkpoint` and
    `freeze_prompt_bank_stage2=true`.

## 5. Phase C: Feature & Regularization Screening (`C1-C5` on `448x224` `pk128`)

All 10 runs (`C1-C5` x `{h0, h1}`) initialized `prompt_bank` from cached
`448x224` Stage-1 checkpoints (`init_stage1_checkpoint`, `gc=true`, fixed final
epoch):

| Arm | Config Diff vs `pk128` (`448x224`) | `h0` EMA (Delta) | `h1` EMA (Delta) | Mean EMA (Delta) | Raw Mean (Delta) | `h0` / `h1` R1 | `h0` / `h1` Same mAP | Final `trip_act` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`C1_reg_sched`** | `ep=12, w2=2, wd=0.03, dp=0.1, ad=0.05, cd=0.1` | 89.69% (`-1.52`) | **90.29%** (`+2.73`) | **89.99%** (**`+0.60`**) | **90.02%** (`+0.68`) | 89.97 / **92.57%** | 99.49 / 99.59% | 0.787 / 0.747 |
| `C2_part_map` | `ep=10, part_map [0.25,0.60], part_aux=0.25 [0,2]` | 90.46% (`-0.75`) | 86.97% (`-0.59`) | 88.72% (`-0.67`) | 88.73% (`-0.61`) | 90.54 / 88.91% | 99.54 / 99.82% | 0.064 / 0.068 |
| `C3_cosface_soft` | `ep=10, cosface s=24 m=0.25, soft_triplet` | 80.52% (`-10.69`) | 76.36% (`-11.21`) | 78.44% (`-10.95`) | 78.01% (`-11.33`) | 81.64 / 79.16% | 99.60 / 99.78% | 0.145 / 0.127 |
| `C4_torso_aug` | `ep=10, erase=0.6 y=[0.2,0.85], jitter, gray=0.15` | 90.87% (`-0.34`) | 85.55% (`-2.01`) | 88.21% (`-1.18`) | 87.95% (`-1.39`) | 91.33 / 87.92% | 99.47 / 99.71% | 0.105 / 0.109 |
| `C5_anchor_02` | `ep=10, alignment_weight=0.2` | 90.08% (`-1.13`) | 87.45% (`-0.11`) | 88.77% (`-0.62`) | 88.71% (`-0.64`) | 90.76 / 87.58% | 99.52 / 99.84% | 0.089 / 0.085 |

- **`C1_reg_sched`** (`img_only`: `89.69 / 90.30%`, `h0` R5/R10 `91.68 / 91.90%`,
  `h1` R5/R10 `94.35 / 94.57%`, `reid=0.905/0.906`, `trip=0.134/0.123`,
  `align=0.141/0.142`, `~61.4m/split`) was the sole Phase C winner, delivering a
  `+2.73 pp` jump on `h1` while climbing monotonically through ep 72 with high
  `triplet_active_fraction` (`0.787 / 0.747`) — a clear signal of
  under-convergence on `h0`.
- **`C2_part_map`** (`img_only`: `90.46 / 86.84%`, `part_aux` `4.56 -> 0.853`),
  **`C3_cosface_soft`** (`img_only`: `80.56 / 76.23%`, severe cross-clothes
  overfitting despite `99.60 / 99.78%` same-clothes mAP), **`C4_torso_aug`**
  (`img_only`: `90.88 / 85.51%`, global jitter/grayscale hurt `h1`), and
  **`C5_anchor_02`** (`img_only`: `90.08 / 87.38%`, confirming
  `alignment_weight=0.1` is optimal) all underperformed `pk128`.

## 6. Phase D: Regularization Calibration & Mechanism Isolation (`D1-D4`)

Phase D tested four targeted hypotheses built directly on `C1_reg_sched`
(`448x224`, `batch_size=128`, `num_instances=4`, `init_stage1_checkpoint`,
`freeze_prompt_bank_stage2=true`, `tfc_weight=0.0`, `alignment_weight=0.1`,
`triplet_metric=cosine`, `backbone_weight_decay=0.03`,
`classifier_dropout=0.1`, `stage2_warmup_epochs=2`):

| Arm | Key Diffs vs `C1` (`dp=0.10, ad=0.05, img_lr=4e-6, lr=2e-4, ema=0.994009, ep=12`) | `h0` EMA (Delta `pk128`) | `h1` EMA (Delta `pk128`) | Mean EMA (Delta `pk128` / `C1`) | Raw Mean | Img-Only Mean | `h0` / `h1` R1 | `h0` / `h1` Same mAP | Final `trip_act` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`D1_light_reg_e14`** *(WINNER)* | `dp=0.05, ad=0.03, img_lr=5e-6, lr=2.5e-4, ep=14` | **91.45%** (`+0.24`) | **91.20%** (`+3.63`) | **91.32%** (**`+1.93`** / `+1.33`) | **91.27%** | **91.34%** | **91.90 / 92.35%** | 99.48 / 99.65% | 0.315 / 0.303 |
| `D3_droppath_only_e14` | `dp=0.08, ad=0.0, img_lr=5e-6, lr=2.5e-4, ep=14` | 91.14% (`-0.07`) | 91.19% (`+3.63`) | 91.17% (`+1.78` / `+1.18`) | 91.11% | 91.17% | 91.68 / 92.13% | 99.44 / 99.63% | 0.457 / 0.440 |
| `D2_c1_long_e18` | `dp=0.10, ad=0.05, img_lr=6e-6, lr=3e-4, ema=0.995, ep=18` | 90.53% (`-0.68`) | 89.88% (`+2.32`) | 90.21% (`+0.82` / `+0.22`) | 90.11% | 90.21% | 90.76 / 90.69% | 99.47 / 99.63% | 0.331 / 0.319 |
| `D4_l2sp20_e12` | `dp=0.0, ad=0.0, l2sp_weight=20.0, ep=12` | 90.50% (`-0.71`) | 87.20% (`-0.37`) | 88.85% (`-0.54` / `-1.14`) | 88.79% | 88.80% | 91.11 / 88.36% | 99.53 / 99.83% | 0.069 / 0.067 |

### Per-Arm Diagnostics

- **`D1_light_reg_e14`** (`70.5m / 69.9m`):
  - `h0`: EMA `91.45%` (peak ep 70 `91.59%`), raw `91.35%` (peak ep 69 `91.66%`),
    img-only `91.46%`, R1/R5/R10 `91.90 / 92.02 / 92.02%`, same `99.48 / 99.55%`,
    final `reid=0.859, trip=0.033, align=0.051, trip_act=0.315`.
    EMA curve (ep 61-74): `56.52 -> 69.16 -> 80.22 -> 85.37 -> 88.65 -> 90.49 ->
    91.14 -> 91.37 -> 91.49 -> 91.59 -> 91.55 -> 91.49 -> 91.50 -> 91.45`.
  - `h1`: EMA `91.20%` (peak ep 70 `91.39%`), raw `91.20%` (peak ep 70 `91.50%`),
    img-only `91.22%`, R1/R5/R10 `92.35 / 95.34 / 96.01%`, same `99.65 / 99.87%`,
    final `reid=0.857, trip=0.031, align=0.051, trip_act=0.303`.
    EMA curve (ep 61-74): `52.21 -> 63.03 -> 77.93 -> 85.96 -> 89.10 -> 90.49 ->
    90.89 -> 91.20 -> 91.35 -> 91.39 -> 91.35 -> 91.23 -> 91.20 -> 91.20`.
  - Both splits peaked together at Stage-2 epoch 10 (mean `91.49%`) and held
    within `~0.17 pp` through epoch 14.
- **`D3_droppath_only_e14`** (`71.7m / 69.8m`):
  - `h0`: EMA `91.14%` (monotonically rising through ep 74), raw `91.07%`,
    img-only `91.14%`, R1/R5/R10 `91.68 / 91.90 / 92.02%`, same `99.44 / 99.40%`,
    final `reid=0.869, trip=0.053, align=0.067, trip_act=0.457`.
  - `h1`: EMA `91.19%` (peak ep 71 `91.23%`), raw `91.14%` (peak ep 66 `91.42%`),
    img-only `91.20%`, R1/R5/R10 `92.13 / 94.79 / 95.34%`, same `99.63 / 99.87%`,
    final `reid=0.869, trip=0.051, align=0.068, trip_act=0.440`.
- **`D2_c1_long_e18`** (`90.4m / 88.8m`):
  - `h0`: EMA `90.53%` (peak ep 70 `90.93%`, drifted down over ep 71-78), raw
    `90.43%`, img-only `90.55%`, R1/R5/R10 `90.76 / 91.79 / 92.02%`, same
    `99.47 / 99.55%`, final `reid=0.855, trip=0.033, align=0.044`.
  - `h1`: EMA `89.88%` (peak ep 69 `90.52%`, drifted down over ep 71-78), raw
    `89.78%`, img-only `89.88%`, R1/R5/R10 `90.69 / 93.90 / 95.12%`, same
    `99.63 / 99.87%`, final `reid=0.855, trip=0.031, align=0.047`.
- **`D4_l2sp20_e12`** (`57.0m / 56.9m`):
  - `h0`: EMA `90.50%` (peak ep 67 `90.99%`, drifted down ep 68-72), raw
    `90.47%`, R5/R10 `92.02 / 92.02%`, final `reid=0.834, trip=0.005, align=0.017`.
  - `h1`: EMA `87.20%` (peak ep 69 `87.39%`, drifted down ep 70-72), raw
    `87.10%`, R5/R10 `92.02 / 93.02%`, final `reid=0.834, trip=0.005, align=0.018`.

## 7. Offline WiSE-FT Probe on `D1_light_reg_e14`

Evaluated with `scripts/experiments/probe_wise_ft.py` (`use_ema=True`, commit
`d328fd2`, native ABI v4), interpolating only floating `vision_model.*`
parameters toward pretrained `google/siglip2-so400m-patch14-384` while keeping
`BNNeck` and `prompt_bank` fixed:

| `alpha` | `h0` mAP (Delta) | `h1` mAP (Delta) | Mean mAP (Delta) | `h0` / `h1` R1 | `h0` / `h1` Img-Only mAP | `h0` / `h1` Same mAP |
|---:|---:|---:|---:|---:|---:|---:|
| **`0.00`** *(locked)* | 91.45% (`+0.00`) | **91.20%** (`+0.00`) | **91.32%** (`+0.00 pp`) | 91.90 / 92.35% | 91.46 / 91.22% | 99.48 / 99.65% |
| `0.05` | 91.46% (`+0.01`) | 91.17% (`-0.03`) | 91.31% (`-0.01 pp`) | 91.90 / 92.46% | 91.47 / 91.19% | 99.47 / 99.68% |
| `0.10` | 91.36% (`-0.09`) | 90.99% (`-0.20`) | 91.18% (`-0.15 pp`) | 91.90 / 92.57% | 91.37 / 91.01% | 99.47 / 99.71% |
| `0.15` | 91.14% (`-0.30`) | 90.56% (`-0.63`) | 90.85% (`-0.47 pp`) | 91.79 / 92.02% | 91.16 / 90.60% | 99.46 / 99.73% |
| `0.20` | 90.76% (`-0.69`) | 89.89% (`-1.31`) | 90.32% (`-1.00 pp`) | 91.56 / 91.02% | 90.77 / 89.92% | 99.46 / 99.74% |

Exact `alpha=0.00` reproducibility was verified against saved training metrics
(`0.9144616983011401` on `h0`, `0.9119515965483912` on `h1`). Because no
positive `alpha` improved both splits, **`alpha=0.0` (standard EMA checkpoint,
no WiSE-FT)** is locked for the final test run.

## 8. Final Locked PRCC Official Test Evaluation (`validation_holdout_ids=0`)

Completed cleanly on AutoDL (`rc=0`, run `prcc-final-test-D1-light-reg-e14`,
`git=d328fd2`, native ABI v4, `bf16`, `num_train_ids=150`, `stage1_epochs=60`,
`epochs=14`, `validation_interval=14`, `seed=0`, `448x224`, `batch_size=128`
`[32x4]`, `gradient_checkpointing=true`, CAL multi-shot protocol, no rerank,
no flip TTA, `alpha=0.0` only):

| Evaluation View | mAP | Rank-1 | Rank-5 | Rank-10 |
|---|---:|---:|---:|---:|
| **Cross-clothes (`test/C`, EMA fused, `beta=0.1`, primary)** | **63.05%** (`0.630462`) | **59.67%** (`0.596669`) | **63.87%** (`0.638724`) | **68.08%** (`0.680779`) |
| Cross-clothes (`test/C`, raw non-EMA fused) | 63.09% (`0.630945`) | 59.61% (`0.596105`) | — | — |
| Cross-clothes (`test/C`, EMA image-only, `beta=0.0`) | 63.05% (`0.630548`) | 59.72% (`0.597234`) | 63.96% (`0.639571`) | 68.11% (`0.681061`) |
| **Same-clothes (`test/B`, EMA fused)** | **99.97%** (`0.999681`) | **100.00%** (`1.000000`) | **100.00%** (`1.000000`) | **100.00%** (`1.000000`) |

### Verification & Diagnostics

- **Exact 16-decimal reproducibility**: Read-only `probe_wise_ft.py --alphas 0.0 --use-ema`
  (`rc=0`, `73s`, strictly `--alphas 0.0` only — no alpha sweep on test)
  reproduced saved `train_metrics` to 16 decimal places (`0.6304619354031413`
  cross-clothes mAP, `0.9996805698292341` same-clothes mAP) and emitted full
  `Rank-1/5/10` for all views.
- **Training trace**: Stage-1 (`60` epochs) `alignment_loss` decreased
  `18.8344 -> 0.8832`; Stage-2 (`14` epochs) finished at epoch 74 with
  `loss=0.9055`, `reid=0.8719`, `triplet=0.0290`, `align=0.0456`, and
  `triplet_active_fraction=0.2918` (matching `D1` holdout's `0.303-0.315`);
  `pid_camera_count_fingerprint=2eb5f8730d96307a79ff17ac4a703239e0011c6bf68dd2d98212062a208556a7`.
- **Runtime**: `6329s` (`105.5m`) full two-stage training + `73s` `alpha=0.0`
  full-rank evaluation.
- **Remote artifacts**: `/root/autodl-tmp/exp-final-test/D1_light_reg_e14_test/`
  (`checkpoints/last.pth` 9.1G, `checkpoints/stage1_last.pth` 4.3G,
  `final_test_summary.json`, `alpha0_eval.json`).

## 9. Reproducible Commands

The winning `D1_light_reg_e14` recipe is packaged as
`t2c_reid/configs/training/dataset/prcc_best.yaml` (`validation_holdout_ids=20`,
`validation_interval=1` by default so tuning never touches the test split):

```bash
# 1. Holdout validation (seed 0 / seed 1)
uv run train dataset=prcc_best seed=0 validation_holdout_seed=0
uv run train dataset=prcc_best seed=0 validation_holdout_seed=1

# 2. Final locked PRCC official test evaluation (all 150 train IDs, final epoch only)
uv run train \
  dataset=prcc_best \
  validation_holdout_ids=0 \
  validation_interval=14 \
  seed=0 \
  checkpoint_dir=checkpoints/prcc-final-best \
  run_name=prcc-final-test-D1-light-reg-e14
```
