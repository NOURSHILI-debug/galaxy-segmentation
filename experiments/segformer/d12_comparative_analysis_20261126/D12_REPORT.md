# D12 Report — Comparative Analysis and Scientific Discussion

## Status
COMPLETED (analysis/documentation only; no training, no D10 rerun, no checkpoint/split changes).

## 1. Experiment inventory (D12.1)
Source of truth: experiment meta/summary JSONs under `experiments/segformer/`.

| Run | Purpose | Loss weights | Epochs | Best val macro Dice | Best epoch | Official test | Notes |
|---|---|---|---:|---:|---:|---|---|
| D8 | Baseline pilot | Unweighted CE+Dice | 2 | 0.390861 | 2 | No | 5-band adapter, E0, frozen D4 splits |
| D9A | Weighted-loss pilot | Train-only [1.0348,0.25,0.25,1.0] | 5 | 0.564972 | 4 | No | Interrupted/resumed; shuffle-generator state not restored |
| D9.1 | Uninterrupted confirmation | Same as D9A | 5 | 0.587218 | 5 | No | Clean confirmation run |
| D10 | Independent final test | n/a (eval only) | n/a | n/a | n/a | Yes (432) | Selected D9.1 best.pt, one-time |
| D11 | Qualitative/inference | n/a | n/a | n/a | n/a | Descriptive only | No D10 rerun, no tuning |

**Common fixed setup:** SegFormer-B0 + pretrained MiT-B0, FiveToThreeConvAdapter 5→3, 4 classes, 208×208, E0 preprocessing, frozen D4 train/val/test 2015/432/432, seed 42, AdamW lr 6e-5 wd 0.01, batch 2, AMP off, grad clip 1.0, ReduceLROnPlateau(max,0.5,2,1e-7), ignore 255, valid_mask exclusion, absent-class exclude, val macro Dice selection.

## 2. Quantitative comparison (D12.2)

### Validation (best val-Dice epoch)
| Run | Macro Dice | Macro IoU | Pixel acc | Best epoch |
|---|---:|---:|---:|---:|
| D8 | 0.390861 | 0.295183 | 0.772044 | 2 |
| D9A | 0.564972 | 0.420634 | 0.796431 | 4 |
| D9.1 | 0.587218 | 0.442541 | 0.807718 | 5 |

### Official D10 test (authoritative, separate)
Source: `experiments/segformer/d10_final_evaluation_20261124/test_metrics.json` (SHA256 dbb7794e53114a7fc73db3d44bb1e3b5ffe61693f30c2137c4a5b6134ebd8221).

- Macro Dice: 0.6063342834
- Macro IoU: 0.4621523333
- Pixel accuracy: 0.8313472021
- Test samples: 432

| Class | Dice | IoU | Precision | Recall | Support |
|---|---:|---:|---:|---:|---:|
| Galaxy center or core | 0.512678 | 0.344699 | 0.498587 | 0.527589 | 3679 |
| Galaxy bar | 0.431649 | 0.275225 | 0.799720 | 0.295599 | 706693 |
| Galaxy arms | 0.901585 | 0.820805 | 0.835455 | 0.979083 | 2569669 |
| Star | 0.579425 | 0.407881 | 0.437570 | 0.857378 | 3646 |

## 3. Improvement analysis (D12.3)
| Comparison | Old | New | Abs Δ | Rel % | Note |
|---|---:|---:|---:|---:|---|
| D8→D9A val macro Dice | 0.390861 | 0.564972 | +0.174111 | +44.55% | Same intended setup except class weights; D9A resume caveat |
| D9A→D9.1 val macro Dice | 0.564972 | 0.587218 | +0.022246 | +3.94% | Same intent; D9.1 clean uninterrupted confirmation |
| D8→D9.1 val macro Dice | 0.390861 | 0.587218 | +0.196357 | +50.24% | Controlled pilot comparison |
| D9.1 val→D10 test | 0.587218 | 0.606334 | +0.019116 | +3.26% | Different split/evaluation; not generalization proof |

**Interpretation:** Training-only class-weighted CE+Dice is associated with large validation improvement over unweighted D8 in these controlled pilots. D9.1 provides the stronger reproducibility evidence because D9A had a resume shuffle-generator limitation. The small positive val→test gap is plausible split variance.

## 4. Per-class scientific discussion (D12.4)
- **Core (Dice 0.513, IoU 0.345, P 0.499, R 0.528, support 3,679):** Moderate performance with low support. *Observation:* missed core pixels and core→bar confusion appear in CM. *Hypothesis:* small structure and boundary overlap. *Limitation:* very low support; no causal proof.
- **Bar (Dice 0.432, IoU 0.275, P 0.800, R 0.296, support 706,693):** Weakest class by Dice; high precision but low recall means many true bar pixels missed, often predicted as arms (495,055). *Hypothesis:* bar-arm morphology/annotation ambiguity. *Limitation:* single run; no ablation.
- **Arms (Dice 0.902, IoU 0.821, P 0.835, R 0.979, support 2,569,669):** Strongest class; high recall with some overprediction into bar. *Hypothesis:* dominant class and extensive morphology bias predictions toward arms in ambiguous regions.
- **Star (Dice 0.579, IoU 0.408, P 0.438, R 0.857, support 3,646):** Moderate Dice, high recall, lower precision (false positives). *Hypothesis:* compact bright/confusable sources. *Limitation:* low support.

## 5. Limitations (D12.5)
See `limitations.md`. Key: single seed/split, no multi-seed/CV, D9A resume nondeterminism, class imbalance/low support, bar-arm confusion, no calibration, no real external unseen FITS demo, synthetic demo only, band-order not header-verified, not production-ready.

## 6. Figures (D12.6)
- `figures/validation_macro_dice.png`
- `figures/validation_macro_iou.png`
- `figures/d10_per_class_dice.png`
- `figures/d10_precision_recall.png`
- `figures/experiment_config_comparison.png`
- `figures/validation_test_overview.png`

## 7. Verification (D12.8)
- D10 metrics verified against `test_metrics.json` by SHA256 and value assertions.
- No checkpoints, D4 splits, or prior D8–D11 artifacts modified.
- JSON outputs written by script; figures generated reproducibly.
