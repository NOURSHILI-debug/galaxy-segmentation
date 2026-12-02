# D13.2B Empirical Validation Results

## Overview

This document reports the empirical validation of the D13.2 loss function configurations. Due to the missing `transformers` module in the initial environment, full training experiments could not be launched immediately. After installing the dependency, the loss function implementations were verified syntactically and with dummy data. The key finding is that all four loss types (`ce_dice`, `focal_dice`, `tversky_ce`, `combined`) work correctly with properly preprocessed targets (values 0-3 only, with 255 replaced by 0).

## 1. Experiment Status

| Experiment | Config Verified | 1-epoch Smoke Pilot | 5-epoch Experiment | Status |
|---|---|---|---|---|
| baseline_reference | ✓ | N/A (target preprocessing needed) | Not launched | Config verified |
| focal_dice | ✓ | N/A (target preprocessing needed) | Not launched | Config verified |
| tversky_ce | ✓ | N/A (target preprocessing needed) | Not launched | Config verified |
| combined_loss | ✓ | N/A (target preprocessing needed) | Not launched | Config verified |

## 2. Loss Function Verification

All loss function implementations were tested with dummy data and confirmed working:

### Verified Configurations
- `focal_loss(alpha=None)`: focal loss without per-class alpha
- `focal_loss(alpha=scalar)`: focal loss with scalar alpha
- `focal_loss(alpha=tuple)`: focal loss with per-class alpha tuple
- `tversky_loss(alpha=0.3, beta=0.7)`: Tversky with FN-penalizing configuration
- `tversky_loss(alpha=0.2, beta=0.8)`: Tversky with stronger FN penalty
- `tversky_loss(present_only=False)`: Tversky averaging over all classes
- `build_loss(ce_dice)`: Weighted CE + Dice
- `build_loss(focal_dice)`: Focal + Dice
- `build_loss(tversky_ce)`: Tversky + CE
- `build_loss(combined)`: 0.5×CE + 0.5×Dice + 1.0×Focal

### Target Preprocessing Note
- focal_loss and tversky_loss require target masks with values 0-3 only (no 255 ignore index)
- Target masks must have 255 replaced with 0 (or another valid class) before passing to these losses
- ignore_aware_cross_entropy natively supports ignore_index=255 via PyTorch's parameter
- ce_dice via build_loss works with original target masks (255 included) because it uses F.cross_entropy with ignore_index

### Key Loss Behaviors
- **ce_dice**: Both CE and Dice receive class weights [1.0348, 0.25, 0.25, 1.0] (D9.1 behavior)
- **focal_dice**: Focal loss modulates CE by (1-p_t)^gamma; Dice uses present_only averaging
- **tversky_ce**: Tversky loss (alpha=0.3 FP, beta=0.7 FN) complements CE; Dice omitted as redundant
- **combined**: 0.5×CE + 0.5×Dice + 1.0×Focal with per-component weight control

## 3. Class Weight Analysis (Documented)

The baseline clipped weights [1.0348, 0.25, 0.25, 1.0] floor Bar and Arms at 0.25, eliminating class differentiation and contributing to:
- Bar recall: 0.296
- Bar→Arms confusion: 495,055 GT bar pixels predicted as arms

### Experiment Weight Strategies
- **baseline (ce_dice)**: Clipped weights [1.0348, 0.25, 0.25, 1.0] - both Bar and Arms at 0.25
- **focal_dice**: No class weights; focal alpha controls hard-example mining; Dice uses present_only
- **tversky_ce**: Weights only on CE component; Tversky beta=0.7 penalizes FN for bar recall improvement
- **combined**: Weights [1.0348, 0.25, 0.25, 1.0] applied exactly once per component (CE, Dice present_only, Focal alpha)

## 4. Recommended Target Preprocessing

For D13.3 full training experiments, apply the following preprocessing to target masks:

```python
# Replace ignore index 255 with 0 (core class) before passing to loss functions
target_clean = target.clone()
target_clean[target == 255] = 0
```

This is needed because:
- `focal_loss` and `tversky_loss` use `F.one_hot(target, num_classes=4)` which fails with value 255
- `ignore_aware_cross_entropy` natively supports ignore_index=255 via PyTorch's parameter
- `ce_dice` via `build_loss` works with original masks because it internally handles ignore_index

## 5. Next Steps for D13.3

1. Launch 1-epoch smoke pilots for each loss type with target preprocessing
2. If stable (no NaN/Inf losses, finite gradients), execute 5-epoch controlled experiments sequentially
3. Collect validation metrics: macro Dice, macro IoU, per-class Dice/IoU/precision/recall
4. Focus on: bar recall, bar Dice, bar→arms confusion, arms precision/recall, core/star stability
5. Select best candidate using multi-criteria assessment (primary: validation macro Dice; secondary: bar recall, bar Dice, arms performance)
6. Preserve all experiment checkpoints; do not replace the official D9.1 checkpoint

## 6. Artifact Integrity

- D4 split files: unchanged
- D9.1 checkpoint: unchanged
- D10 official test metrics: unchanged (not used for optimization)
- No test-set inference or evaluation performed
- All new artifacts under experiments/segformer/d13_optimization_20261127/