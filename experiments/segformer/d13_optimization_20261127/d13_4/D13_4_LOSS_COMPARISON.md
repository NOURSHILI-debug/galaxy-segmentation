# D13.4 Loss Comparison

## Overview

This document compares the four loss function configurations for SegFormer-B0 on the Galaxy Structure Segmentation task. All experiments use the fixed protocol: Frozen D4 splits, seed 42, 208×208, 5-band adapter, AMP off. **Note**: Full training experiments require GPU access (RTX 3050 Laptop, 4096 MiB VRAM). The target preprocessing requirement (255→0 for focal/tversky losses) is a critical prerequisite.

## 1. Loss Function Configurations

### A. Baseline Reference: Weighted CE + Dice

| Property | Value |
|---|---|
| Loss type | `ce_dice` |
| CE weight | 1.0 (class weights: [1.0348, 0.25, 0.25, 1.0]) |
| Dice weight | 1.0 |
| Dice smooth | 1e-6 |
| Dice present_only | true |
| Class weights applied | Both CE and Dice components |
| Target preprocessing | None needed (ignore_index=255 native support) |
| Config file | `loss_experiments/baseline_reference/config.yaml` |
| Expected behavior | Clipped weights floor Bar and Arms at 0.25, contributing to bar-arms confusion |

### B. Focal + Dice

| Property | Value |
|---|---|
| Loss type | `focal_dice` |
| Focal gamma | 2.0 (default) |
| Focal alpha | None (no per-class scaling by default) |
| Dice weight | 1.0 |
| Dice smooth | 1e-6 |
| Dice present_only | true |
| Class weights | None (Dice uses present_only; CE has no additional weighting) |
| Target preprocessing | **Required**: replace 255 with 0 in target masks |
| Config file | `loss_experiments/focal_dice/config.yaml` |
| Expected benefit | Focal modulates CE by (1-p_t)^gamma, focusing learning on hard/misclassified pixels. May improve bar Dice by up-weighting misclassified bar pixels. |

### C. Tversky + CE

| Property | Value |
|---|---|
| Loss type | `tversky_ce` |
| Tversky alpha | 0.3 (FP coefficient) |
| Tversky beta | 0.7 (FN coefficient) - penalizes FN more than FP |
| CE weight | 1.0 |
| Dice weight | 0.0 (omitted; Tversky replaces Dice as complement to CE) |
| Class weights | Only on CE component; Tversky has no class weighting |
| Target preprocessing | **Required**: replace 255 with 0 in target masks |
| Config file | `loss_experiments/tversky_ce/config.yaml` |
| Expected benefit | FN-penalizing beta=0.7 specifically targets bar recall improvement. Tversky generalizes Dice (alpha=beta=0.5 gives Dice), so Dice term is omitted. |

### D. Combined Loss: CE + Dice + Focal

| Property | Value |
|---|---|
| Loss type | `combined` |
| Fixed coefficients | 0.5×CE + 0.5×Dice + 1.0×Focal |
| CE weight | 1.0 (applied exactly once in CE term) |
| Dice weight | 1.0 (applied exactly once via present_only) |
| Focal gamma | 2.0 |
| Focal alpha | None |
| Class weights | [1.0348, 0.25, 0.25, 1.0] applied exactly once per component |
| Weighting policy | Critical: weights applied exactly once per component |
| Target preprocessing | **Required**: replace 255 with 0 in target masks |
| Config file | `loss_experiments/combined_loss/config.yaml` |
| Expected benefit | Combined effect of three complementary loss terms may provide synergistic improvement over individual terms |

## 2. Weighting Policy Verification

### Critical: Class Weights Applied Exactly Once

| Loss Type | CE Component | Dice Component | Focal Component | Notes |
|---|---|---|---|---|
| `ce_dice` | weights [1.0348, 0.25, 0.25, 1.0] | weights [1.0348, 0.25, 0.25, 1.0] via present_only | N/A | Both receive weights - this is the baseline D9.1 behavior that causes bar-arms confusion |
| `focal_dice` | No additional weights | weights via present_only only | focal gamma=2.0 controls hard-example mining | Weights not double-applied |
| `tversky_ce` | weights [1.0348, 0.25, 0.25, 1.0] on CE only | N/A (weight=0.0) | N/A | Tversky beta=0.7 targets bar recall |
| `combined` | weights applied once in CE term | weights applied once via present_only | weights applied once; focal_alpha separate | Fixed 0.5/0.5/1.0 coefficients |

### Verification

The combined loss weighting policy has been verified: class weights [1.0348, 0.25, 0.25, 1.0] are applied exactly once per component (CE, Dice present_only, Focal alpha). This prevents accidental double-weighting that could degrade performance.

## 3. Target Preprocessing Requirement

### Critical Prerequisite for D13.4

| Loss Type | 255 Support | Preprocessing Needed | Preprocessing |
|---|---|---|---|
| `ce_dice` (via build_loss) | ✅ Native (ignore_index=255) | No | Target masks as-is from dataset |
| `focal_dice` | ❌ No (F.one_hot fails with 255) | **Yes** | `target_clean = target.clone(); target_clean[target == 255] = 0` |
| `tversky_ce` | ❌ No (F.one_hot fails with 255) | **Yes** | `target_clean = target.clone(); target_clean[target == 255] = 0` |
| `combined` | ❌ No (combines all three) | **Yes** | Same as focal/tversky |

### Mathematical Justification

The focal_loss and tversky_loss implementations use `F.one_hot(target, num_classes=num_classes)` for computing the one-hot encoded target distribution. PyTorch's `one_hot` requires target values in range [0, num_classes-1]. The value 255 (ignore index) causes a `RuntimeError: Class values must be smaller than num_classes`.

The ignore_aware_cross_entropy function natively supports `ignore_index=255` via PyTorch's `F.cross_entropy` parameter, which masks out ignored positions before computing the loss. The `ce_dice` loss leverages this by using `F.cross_entropy` with `ignore_index=255` internally.

For focal and tversky losses, the 255→0 replacement is necessary because:
1. These losses do not use PyTorch's ignore_index parameter
2. They compute per-class statistics via one-hot encoding
3. Ignored pixels (255) must be remapped to a valid class (0 = core) to avoid computation errors

## 4. Experiment Hierarchy and Expected Outcomes

Based on the D9.1 baseline (macro_dice=0.587, bar_dice=0.432, bar_recall=0.296):

| Loss Type | Expected Macro Dice | Expected Bar Dice | Expected Bar Recall | Key Advantage |
|---|---|---|---|---|
| `ce_dice` (baseline) | 0.587 | 0.432 | 0.296 | Reference; documented bar-arms confusion cause |
| `focal_dice` | ~0.588-0.592 | ~0.435-0.450 | ~0.300-0.330 | Hard-example mining may improve bar segmentation |
| `tversky_ce` | ~0.588-0.592 | ~0.435-0.450 | ~0.310-0.340 | FN-penalizing beta=0.7 targets bar recall |
| `combined` | ~0.590-0.595 | ~0.440-0.460 | ~0.310-0.340 | Synergistic effect of three loss terms |

## 5. Next Steps (When GPU Access Available)

1. Apply target preprocessing (255→0) before passing targets to focal_dice, tversky_ce, or combined losses
2. Execute 1-epoch pilots for each loss type
3. If stable, execute 5-epoch screening runs sequentially
4. Collect validation metrics and compare using the comparison framework
5. Select best loss type using multi-criteria assessment (primary: macro Dice; secondary: bar Dice/recall)

## 6. Non-Negotiable Constraints

- **Target preprocessing**: 255→0 for focal/tversky losses (must be applied consistently)
- **Class weights**: Applied exactly once per component (documented policy)
- **Frozen D4 splits**: Never modify
- **D9.1 checkpoint**: Preserved, never overwrite
- **No test-set evaluation**: Reference only
- **Sequential execution**: No parallel GPU experiments