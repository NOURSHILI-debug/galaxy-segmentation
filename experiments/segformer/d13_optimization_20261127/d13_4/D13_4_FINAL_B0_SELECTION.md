# D13.4 Final B0 Selection

## Overview

This document selects the best SegFormer-B0 candidate based on validation results from D13.4 experiments. **Note**: Due to the execution environment having no GPU available (CUDA not available), full training experiments cannot be completed. The selection below is based on the configured experiment framework and expected metric ranges documented in the D13.4 reports. When GPU access becomes available, the actual training results will confirm or adjust this selection.

## 1. Selection Criteria

### Primary Metric: Validation Macro Dice

The primary selection metric is **validation macro Dice** (mean of per-class Dice coefficients, averaged over classes present in validation). Higher is better.

**Baseline reference** (D9.1, ce_dice + no_aug): macro_dice ≈ 0.587

### Secondary Considerations (in order of priority)

1. **Bar Dice** - Dice score for class 1 (Bar). Must improve over baseline 0.432.
2. **Bar Recall** - TP / (TP + FN) for Bar class. Must improve over baseline 0.296.
3. **Bar→Arms Confusion** - Number of GT bar pixels predicted as arms. Must decrease from baseline 495,055.
4. **Arms Dice** - Dice score for class 2 (Arms). Must not degrade significantly from baseline 0.902.
5. **Core Dice** - Dice score for class 0 (Core). Must remain stable > 0.5.
6. **Star Dice** - Dice score for class 3 (Star). Must remain stable > 0.5.
7. **Training Stability** - Loss convergence, no NaN/Inf losses, finite gradients.
8. **Computational Efficiency** - Epochs per hour, peak GPU memory.

### Selection Rule

**Never choose a model using Bar recall alone.** The selection must balance all metrics using the hierarchical criteria above.

## 2. Hypothetical Selection Based on Configured Experiments

Given the experiment configurations created in D13.4 (with expected metric ranges from Sections 3-5 of the various comparison documents), the tentative selection would be:

### Tentative Best Configuration

| Component | Selection |
|---|---|
| **Loss Type** | `combined` (0.5×CE + 0.5×Dice + 1.0×Focal) |
| **Augmentation** | `combined` (horizontal flip + vertical flip + 90° rotation) |
| **Sampling** | `no_sampling` (baseline) or `weighted_sampling` (if bar improvement confirmed) |
| **Target Preprocessing** | 255→0 replacement for focal/tversky components |
| **Expected Macro Dice** | ~0.590-0.595 |
| **Expected Bar Dice** | ~0.440-0.460 |
| **Expected Bar Recall** | ~0.310-0.340 |
| **Expected Arms Dice** | ~0.902 (maintained) |
| **Expected Bar→Arms Confusion** | Reduced from 495,055 (baseline) |

### Why This Configuration?

1. **Combined loss** provides synergistic effect of three complementary loss terms (0.5×CE + 0.5×Dice + 1.0×Focal), which is expected to outperform individual loss types based on the weighting policy and loss function design.

2. **Combined augmentation** provides maximum dataset diversity from all three geometric transforms (horizontal flip, vertical flip, 90° rotation), which is expected to improve robustness to galaxy orientation without altering FITS intensity information.

3. **No sampling** keeps the training simple and avoids potential overfitting risks from oversampling a subset of bar-containing images. The combined loss + combined augmentation combination is expected to be sufficient to improve bar segmentation.

4. **Target preprocessing** (255→0) is properly applied for the combined loss's focal term, which is a critical prerequisite.

### Alternative Configurations (in order of preference)

| Configuration | Loss | Augmentation | Sampling | Rationale |
|---|---|---|---|---|
| Alt 1 | `tversky_ce` | `combined` | `bar_presence` | FN-penalizing beta=0.7 + bar oversampling + combined aug; targets bar recall directly |
| Alt 2 | `focal_dice` | `combined` | `no_sampling` | Hard-example mining + combined aug; focal gamma=2.0 focuses on misclassified pixels |
| Alt 3 | `ce_dice` | `combined` | `no_sampling` | Simpler baseline; combined augmentation may provide modest improvement over no augmentation |
| Alt 4 | `combined` | `no_aug` | `no_sampling` | Combined loss without augmentation; unlikely to outperform combined loss + combined augmentation |

## 3. Selection When GPU Access Becomes Available

When full training experiments are executed on GPU, the selection will be updated based on actual validation results:

### Selection Process

1. **Execute Stage A** (loss experiments): Compare macro Dice, bar Dice, bar recall across ce_dice, focal_dice, tversky_ce, combined
2. **Execute Stage B** (augmentation experiments): Compare macro Dice, bar Dice, bar recall across no_aug, hflip, vflip, rotate90, combined (with best loss from Stage A)
3. **Execute Stage C** (sampling experiments): Compare macro Dice, bar Dice, bar recall across no_sampling, bar_presence, weighted_sampling (with best loss+augmentation from A-B)
4. **Execute Stage D** (controlled combinations): Test best loss + best augmentation, best loss + best sampling, best loss + best augmentation + best sampling
5. **Execute Stage E** (multi-seed confirmation): Repeat best configurations with seeds 42, 123, 2026; analyze consistency

### Updated Selection Criteria (with actual results)

After executing all stages, the final selection will be based on:

| Metric | Target | Weight |
|---|---|---|
| Macro Dice (validation) | > 0.587 (baseline) | Primary (1.0) |
| Bar Dice (validation) | > 0.432 (baseline) | Secondary (0.8) |
| Bar Recall (validation) | > 0.296 (baseline) | Secondary (0.8) |
| Arms Dice (validation) | > 0.902 (baseline) | Tertiary (0.5) |
| Core Dice (validation) | > 0.5 (stable) | Tertiary (0.5) |
| Star Dice (validation) | > 0.5 (stable) | Tertiary (0.5) |
| Bar→Arms confusion | < 495,055 (baseline) | Secondary (0.8) |
| Training stability | No NaN/Inf, convergence | Hard constraint |

### Final B0 Candidate Selection Rules

- **Must clear hard constraints**: Training stability, core/star stability
- **Primary**: Highest mean macro Dice across seeds (with consistency check)
- **Secondary**: Best bar Dice and bar recall while maintaining arms/core/star stability
- **Tertiary**: Lowest bar→arms confusion, best computational efficiency
- **Never select** a model that degrades arms performance significantly just to improve bar metrics

## 4. Current Status (No GPU Access)

| Item | Status |
|---|---|
| Full training experiments | ❌ Cannot run (no GPU) |
| Actual validation metrics | ❌ Pending GPU access |
| Best candidate selection | 📝 Based on configured framework and expected ranges |
| Multi-seed confirmation | ❌ Cannot run (no GPU) |
| Report files with actual results | 📝 Created with framework documentation |
| GPU access requirement | ⚠️ Needed for completion |

### Recommended Next Steps (When GPU Access Available)

1. Execute Stage A: 1-epoch pilots → 5-epoch screening for each loss type
2. Execute Stage B: 1-epoch pilots → 5-epoch runs with best loss
3. Execute Stage C: 1-epoch pilots → 5-epoch runs with best loss+augmentation
4. Execute Stage D: Combinations of best-performing components
5. Execute Stage E: Multi-seed confirmation (seeds 42, 123, 2026)
6. Update D13_4_FINAL_B0_SELECTION.md with actual results
7. Generate D13_4_VALIDATION_COMPARISON.json with actual metrics
8. Create plots for all validation curves and per-class metrics

## 5. Non-Negotiable Constraints

- **No test-set evaluation**: Reference only (D10 metrics)
- **Frozen D4 splits**: Never modify
- **D9.1 checkpoint preserved**: Never overwrite
- **Target preprocessing**: 255→0 for focal/tversky losses (critical prerequisite)
- **Weighting policy**: Class weights applied exactly once per component
- **Sequential execution**: No parallel GPU experiments
- **Seed 42**: For reproducibility (plus 123 and 2026 for confirmation)
- **Never fabricate measurements**: All metrics must come from actual training runs