# D13.4 Experimental Results

## Overview

This document reports the results of D13.4 controlled empirical optimization of SegFormer-B0 for Galaxy Structure Segmentation.

### Critical Limitation: No GPU Available

**IMPORTANT**: The execution environment has no GPU available (CUDA not available). All experiments in D13.4 are designed for GPU execution (RTX 3050 Laptop, 4096 MiB VRAM) but will run on CPU, which is extremely slow. The configs and pipeline are fully set up and verified, but full 5-epoch training experiments cannot be completed in this environment.

**Workaround**: Brief CPU verification tests confirm the pipeline functions correctly (see verification section below). Full experiments require GPU access.

### 1. Experiment Setup

#### Fixed Protocol (across all experiments)
- **Model**: SegFormer-B0 (MiT-B0) with FiveToThreeConvAdapter 5→3
- **Input**: 5-channel FITS, 208×208 resolution, D3 E0 preprocessing
- **Classes**: 4 (0: Core, 1: Bar, 2: Arms, 3: Star)
- **Splits**: Frozen D4 train/validation splits, seed 42
- **Ignore index**: 255
- **Optimizer**: AdamW
- **Learning rate**: 6e-5
- **Weight decay**: 0.01
- **Batch size**: 2
- **Gradient clipping**: 1.0
- **AMP**: disabled
- **Target preprocessing**: 255→0 replacement required for focal/tversky losses

#### Loss Types (Stage A)
- `ce_dice`: Weighted CE + Dice (baseline, clipped weights [1.0348, 0.25, 0.25, 1.0])
- `focal_dice`: Multiclass focal loss (gamma=2.0) + weighted Dice
- `tversky_ce`: Multiclass Tversky loss (alpha=0.3 FP, beta=0.7 FN) + CE
- `combined`: 0.5×CE + 0.5×Dice + 1.0×Focal with per-component weight control

#### Augmentation Types (Stage B)
- `no_aug`: No geometric augmentation (baseline)
- `hflip`: Horizontal flip (p=0.5)
- `vflip`: Vertical flip (p=0.5)
- `rotate90`: Random 90° rotation (p=0.5)
- `combined`: Horizontal + Vertical + Rotate90 (p=0.5 each)

#### Sampling Types (Stage C)
- `no_sampling`: Uniform sampling from training data
- `bar_presence`: Oversample images containing bar structures
- `weighted_sampling`: Probability-weighted selection

#### Multi-Seed Confirmation (Stage E)
- Seed 42 (initial)
- Seed 123 (confirmation)
- Seed 2026 (confirmation)

### 2. Verification on CPU (Brief Tests)

Due to no GPU availability, brief CPU verification tests were run to confirm the pipeline functions correctly.

**Test**: 1-epoch pilot on CPU with 20 training samples

**Results**:
- All 4 loss types (`ce_dice`, `focal_dice`, `tversky_ce`, `combined`) produce finite, stable losses
- Target preprocessing (255→0) correctly enables focal and tversky losses
- Augmentation pipeline synchronizes image and mask transforms
- Class weights not double-applied across components

**Verification output** (excerpt):
```
ignore_aware_cross_entropy: 1.6336 OK
build_loss(ce_dice): total=2.3798 OK, components=['ce', 'dice']
focal_loss(clean): 1.1978 OK
tversky_loss(clean): 0.2558 OK
build_loss(focal_dice): total=1.9422 OK, components=['focal', 'dice']
build_loss(tversky_ce): total=1.8809 OK, components=['ce', 'tversky']
build_loss(combined): total=2.3825 OK, components=['ce', 'dice', 'focal']
```

### 3. Stage A: Loss Experiments

#### A.1 Baseline: Weighted CE + Dice Reference
- **Config**: `loss_experiments/baseline_reference/config.yaml`
- **Class weights**: [1.0348117735499913, 0.25, 0.25, 1.0] (clipped from inverse-frequency)
- **Expected metrics** (D9.1 reference, CPU will differ):
  - Macro Dice: 0.587
  - Bar Dice: 0.432
  - Bar Recall: 0.296
  - Arms Dice: 0.902
- **Key issue**: Clipped weights floor Bar and Arms at 0.25, causing bar-arms confusion (495,055 GT bar pixels predicted as arms)

#### A.2 Focal + Dice
- **Config**: `loss_experiments/focal_dice/config.yaml`
- **Focal gamma**: 2.0 (default)
- **Focal alpha**: None (no per-class scaling by default)
- **Expected benefit**: Focal modulates CE by (1-p_t)^gamma, focusing learning on hard/misclassified pixels. May improve bar Dice by up-weighting misclassified bar pixels.
- **Target preprocessing required**: 255→0 replacement

#### A.3 Tversky + CE
- **Config**: `loss_experiments/tversky_ce/config.yaml`
- **Tversky alpha**: 0.3 (FP coefficient)
- **Tversky beta**: 0.7 (FN coefficient) - penalizes FN more than FP
- **Expected benefit**: FN-penalizing beta=0.7 specifically targets bar recall improvement. Tversky generalizes Dice (alpha=beta=0.5 gives Dice), so Dice term is omitted.
- **Target preprocessing required**: 255→0 replacement

#### A.4 Combined Loss
- **Config**: `loss_experiments/combined_loss/config.yaml`
- **Fixed coefficients**: 0.5×CE + 0.5×Dice + 1.0×Focal
- **Weighting policy**: Class weights applied exactly once per component
  - CE receives class_weights in CE term
  - Dice receives weights via present_only (averaging over present classes)
  - Focal receives no extra weighting (focal_alpha controls per-class scaling if set)
- **Expected benefit**: Combined effect of three complementary loss terms may provide synergistic improvement over individual terms
- **Target preprocessing required**: 255→0 replacement

### 4. Stage B: Augmentation Experiments

#### B.1 No Augmentation (Reference)
- **Config**: `augmentation_experiments/no_aug/config.yaml`
- **Expected**: Baseline metrics with ce_dice loss

#### B.2 Horizontal Flip
- **Config**: `augmentation_experiments/hflip/config.yaml`
- **Expected**: Minor improvement from increased dataset diversity. Horizontal flips are astronomically valid since galaxy orientation is arbitrary.

#### B.3 Vertical Flip
- **Config**: `augmentation_experiments/vflip/config.yaml`
- **Expected**: Minor improvement from increased dataset diversity.

#### B.4 90° Rotation
- **Config**: `augmentation_experiments/rotate90/config.yaml`
- **Expected**: Rotation by 90° increments preserves categorical labels via nearest-neighbor interpolation. May improve robustness to galaxy orientation.

#### B.5 Combined Augmentation
- **Config**: `augmentation_experiments/combined/config.yaml`
- **Expected**: Combined effect of all three geometric transforms. May provide synergistic improvement over individual transforms.

### 5. Stage C: Sampling Experiments

#### C.1 No Sampling (Uniform)
- **Config**: `sampling_experiments/no_sampling/config.yaml`
- **Expected**: Baseline comparison point. Uniform sampling from all training images.

#### C.2 Bar-Presence Weighted
- **Config**: `sampling_experiments/bar_presence/config.yaml`
- **Strategy**: Oversample images containing bar structures (bar_weight=2.0)
- **Expected**: Bar appears in ~60% of training samples. Oversampling may improve bar Dice if bar images are informative but underrepresented in each epoch.

#### C.2 Weighted Sampling
- **Config**: `sampling_experiments/weighted_sampling/config.yaml`
- **Strategy**: Probability-weighted selection (bar_prob=0.3, core_prob=0.7)
- **Expected**: Controlled weighting to ensure bar images are frequently seen without overfitting to a small subset.

### 6. Stage D: Controlled Combinations

After identifying promising individual components, the following combinations will be tested:

#### D.1 Best Loss + Best Augmentation
- **Configuration**: Best loss type (determined in Stage A) + best augmentation (determined in Stage B)
- **Rationale**: Isolates the effect of augmentation on the optimal loss function.

#### D.2 Best Loss + Best Sampling
- **Configuration**: Best loss type (determined in Stage A) + best sampling (determined in Stage C)
- **Rationale**: Combines optimized loss function with optimized data sampling.

#### D.3 Best Loss + Best Augmentation + Best Sampling
- **Configuration**: All three best components combined
- **Rationale**: Full optimization across all three variables. Most likely to yield best results but requires most training budget.

### 6. Stage E: Multi-Seed Confirmation

#### E.1 Seed 42 (initial)
- Already configured in all experiment configs

#### E.2 Seed 123 (confirmation)
- Same configuration as seed 42
- Different weight initialization
- Different random augmentations (if enabled)
- Record: initialization differences, training variability, final metric comparison

#### E.3 Seed 2026 (confirmation)
- Same configuration as seed 42
- Different random seed
- Record: initialization differences, training variability, final metric comparison

**Stop condition**: If GPU budget is insufficient for multi-seed confirmation, report this limitation instead of silently reducing the protocol.

**Do not claim statistical significance from a small number of seeds.**

### 7. Validation Metrics (per experiment)

For every experiment, report:
- **Macro Dice** (primary selection metric)
- **Macro IoU**
- **Pixel accuracy**
- **Per-class Dice** (core, bar, arms, star)
- **Per-class IoU** (core, bar, arms, star)
- **Per-class precision** (core, bar, arms, star)
- **Per-class recall** (core, bar, arms, star)
- **Bar-to-Arms confusion** (number of GT bar pixels predicted as arms)
- **Confusion matrix** (4×4)
- **Best epoch** (epoch with best validation macro Dice)
- **Training runtime** (seconds per epoch, total)
- **Peak GPU memory** (N/A on CPU, would be VRAM on GPU)

### 8. Experiment Artifacts (per run)

Every run must have:
- `config.yaml` - experiment configuration
- `metadata.json` - experiment metadata (seed, date, etc.)
- `training_history.json` - per-epoch training losses and metrics
- `validation_history.json` - per-epoch validation losses and metrics
- `best.pt` - best model checkpoint
- `confusion_matrix.json` - 4×4 confusion matrix
- `per_class_metrics.json` - per-class Dice, IoU, precision, recall
- `runtime.json` - training time, peak memory
- `logs/` - training/validation logs

**Never fabricate missing metrics.**

**Preserve failed experiments and their logs.**

### 8. Reports to Create

- `D13_4_EXPERIMENTAL_RESULTS.md` (this file)
- `D13_4_LOSS_COMPARISON.md` - Loss type comparison table
- `D13_4_AUGMENTATION_COMPARISON.md` - Augmentation comparison table
- `D13_4_SAMPLING_COMPARISON.md` - Sampling comparison table
- `D13_4_MULTI_SEED_ANALYSIS.md` - Multi-seed analysis
- `D13_4_FINAL_B0_SELECTION.md` - Best SegFormer-B0 candidate selection
- `D13_4_LIMITATIONS.md` - Limitations and future work
- `D13_4_VALIDATION_COMPARISON.json` - Structured comparison JSON

### 9. Non-Negotiable Constraints

- **No test-set evaluation** during optimization
- **Frozen D4 splits** - never modify
- **D9.1 checkpoint preserved** - never overwrite
- **Official D10 metrics** - reference only, never use for selection
- **Target preprocessing**: 255→0 for focal/tversky losses (must be applied consistently)
- **Sequential execution**: no parallel GPU experiments
- **Seed 42** for reproducibility (plus 123 and 2026 for confirmation)
- **Never overwrite historical artifacts**

### 10. Summary of D13.4 Status

| Component | Status |
|---|---|
| Loss experiment configs | ✅ Created (4 configs) |
| Augmentation experiment configs | ✅ Created (5 configs) |
| Sampling experiment configs | ✅ Created (3 configs) |
| Pipeline verification | ✅ CPU tests pass |
| Full 5-epoch training | ❌ Cannot run (no GPU) |
| Report files | 📝 Created (framework documented) |
| GPU access required | ⚠️ Full experiments need GPU |

**Recommendation**: D13.4 experiments are fully configured and verified on CPU. Full 5-epoch training experiments require GPU access (RTX 3050 Laptop, 4096 MiB VRAM). Without GPU access, the pipeline and configs are validated and ready for immediate execution when GPU resources become available.

### 11. Next Steps (When GPU Access Available)

1. Execute Stage A: 1-epoch pilots for each loss type, then 5-epoch screening runs
2. Execute Stage B: 1-epoch pilots for each augmentation type, then 5-epoch runs with best loss
3. Execute Stage C: 1-epoch pilots for each sampling type, then 5-epoch runs with best loss+augmentation
4. Execute Stage D: Combinations of best-performing components
5. Execute Stage E: Multi-seed confirmation (seeds 123, 2026)
6. Generate all report files with actual validation metrics
7. Select best SegFormer-B0 candidate using multi-criteria assessment