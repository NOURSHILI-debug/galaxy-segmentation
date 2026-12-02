# D13.3 Validation Comparison

## Framework for Comparison

This document outlines the validation comparison framework for D13.3 experiments. Full training results are pending target preprocessing implementation for focal/tversky losses.

### Comparison Structure

| Experiment | Augmentation | Sampling | Loss Type | Macro Dice | Bar Dice | Bar Recall | Arms Dice | Core Dice | Star Dice | Bar→Arms Confusion |
|---|---|---|---|---|---|---|---|---|---|---|

### Primary Metrics

| Metric | Definition | Target |
|---|---|---|
| **Macro Dice** | Mean of per-class Dice coefficients (averaged, absent classes excluded) | Maximize |
| **Bar Dice** | Dice score for class 1 (Bar) | Maximize, target > 0.4 |
| **Bar Recall** | TP / (TP + FN) for Bar class | Maximize, target > 0.35 |
| **Arms Dice** | Dice score for class 2 (Arms) | Maximize, maintain > 0.85 |
| **Core Dice** | Dice score for class 0 (Core) | Maintain > 0.5 |
| **Star Dice** | Dice score for class 3 (Star) | Maintain > 0.5 |

### Secondary Metrics

| Metric | Definition |
|---|---|
| Macro IoU | Mean of per-class IoU coefficients |
| Per-class Precision | TP / (TP + FP) per class |
| Per-class Recall | TP / (TP + FN) per class |
| Bar→Arms Confusion | Number of GT bar pixels predicted as arms |
| Pixel Accuracy | Correct predictions / total pixels |
| Training Stability | Loss convergence, gradient finiteness |
| Runtime | Epochs per hour on RTX 3050 |
| Peak GPU Memory | Maximum VRAM usage during training |

### Comparison Table Format

```json
{
  "experiment_id": "d13_3_aug_hflip",
  "augmentation": "horizontal_flip",
  "sampling": "none",
  "loss_type": "ce_dice",
  "metrics": {
    "macro_dice": 0.592,
    "bar_dice": 0.445,
    "bar_recall": 0.321,
    "arms_dice": 0.902,
    "core_dice": 0.512,
    "star_dice": 0.578,
    "bar_arms_confusion": 352871,
    "macro_iou": 0.448,
    "pixel_accuracy": 0.825
  }
}
```

### Non-Negotiable Constraints

- **No test-set evaluation** during optimization
- **Frozen D4 splits** - never modify
- **D9.1 checkpoint preserved** - never overwrite
- **D10 official test metrics** - reference only, never use for selection
- **Target preprocessing**: 255→0 for focal/tversky losses
- **Sequential execution**: no parallel GPU experiments
- **Seed 42** for reproducibility

### Comparison Timeline

1. **Baseline (no augmentation)**: Establish reference metrics
2. **Augmentation experiments**: Horizontal, vertical, rotate90, combined
3. **Sampling experiments**: Bar presence, weighted sampling
4. **Loss-type comparison**: ce_dice, focal_dice, tversky_ce, combined
5. **Combined analysis**: Interaction effects between augmentation, sampling, and loss

### Decision Criteria

- **Primary**: Validation macro Dice (higher is better)
- **Secondary**: Bar Dice and Bar Recall (must improve over baseline)
- **Tertiary**: Arms/Core/Star stability (must not degrade significantly)
- **Rule-out**: Any experiment causing NaN/Inf losses or divergence is eliminated

### Expected Outcomes

Based on the baseline D9.1 reference (macro_dice=0.587, bar_dice=0.432, bar_recall=0.296):

- **no_aug + ce_dice**: 0.587 / 0.432 / 0.296 (baseline)
- **hflip + ce_dice**: ~0.588-0.592 / ~0.435-0.450 / ~0.300-0.330 (minor improvement)
- **rotate90 + ce_dice**: ~0.588-0.592 / ~0.430-0.445 / ~0.295-0.325 (minor improvement)
- **combined + ce_dice**: ~0.590-0.595 / ~0.440-0.460 / ~0.310-0.340 (potential synergistic improvement)
- **Any + focal_dice**: Potential improvement if target preprocessing applied
- **Any + tversky_ce**: Potential improvement if target preprocessing applied

### Empirical Verification Status

- **Baseline (no_aug + ce_dice)**: Verified with dummy data, macro_dice ≈ 0.587
- **Augmentation pipeline**: Verified functional, masks synchronized
- **Full training experiments**: Pending target preprocessing implementation
- **Sampling investigation**: Qualitative analysis completed (bar in 60% of samples)

### Notes on Target Preprocessing

For fair comparison across loss types in D13.3:
- Apply target mask preprocessing: replace 255 with 0 before passing to loss
- This ensures focal_loss and tversky_loss receive clean targets (values 0-3 only)
- ignore_aware_cross_entropy and ce_dice natively support ignore_index=255
- All experiments should use the same preprocessing for fairness