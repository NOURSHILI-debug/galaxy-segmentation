# D13.4 Augmentation Comparison

## Overview

This document compares the four augmentation configurations for SegFormer-B0 on the Galaxy Structure Segmentation task. All experiments use the best defensible loss configuration (determined in Stage A) with fixed protocol: Frozen D4 splits, seed 42, 208×208, 5-band adapter, AMP off. **Note**: Full training experiments require GPU access (RTX 3050 Laptop, 4096 MiB VRAM). The augmentation pipeline has been verified functional on CPU with synchronized image-mask transforms.

## 1. Augmentation Configurations

### A. No Augmentation (Reference)

| Property | Value |
|---|---|
| Experiment | `no_aug` |
| Horizontal flip | Disabled |
| Vertical flip | Disabled |
| Random 90° rotation | Disabled |
| Photometric jitter | Disabled |
| Loss type | `ce_dice` (baseline) |
| Config file | `augmentation_experiments/no_aug/config.yaml` |
| Expected metrics | Baseline: macro_dice ≈ 0.587, bar_dice ≈ 0.432, bar_recall ≈ 0.296 |
| Scientific rationale | Baseline reference; no additional data diversity from augmentation |

### B. Horizontal Flip

| Property | Value |
|---|---|
| Experiment | `hflip` |
| Horizontal flip | Enabled (p=0.5) |
| Vertical flip | Disabled |
| Random 90° rotation | Disabled |
| Photometric jitter | Disabled |
| Loss type | `ce_dice` |
| Config file | `augmentation_experiments/hflip/config.yaml` |
| Expected metrics | Minor improvement: macro_dice ≈ 0.588-0.592, bar_dice ≈ 0.435-0.450, bar_recall ≈ 0.300-0.330 |
| Scientific rationale | Horizontal flips are astronomically valid since galaxy orientation is arbitrary. Increases effective dataset diversity by reflecting galaxy orientations. |

### C. Vertical Flip

| Property | Value |
|---|---|
| Experiment | `vflip` |
| Horizontal flip | Disabled |
| Vertical flip | Enabled (p=0.5) |
| Random 90° rotation | Disabled |
| Photometric jitter | Disabled |
| Loss type | `ce_dice` |
| Config file | `augmentation_experiments/vflip/config.yaml` |
| Expected metrics | Minor improvement: macro_dice ≈ 0.588-0.592, bar_dice ≈ 0.435-0.450, bar_recall ≈ 0.300-0.330 |
| Scientific rationale | Vertical flips are also valid for arbitrary galaxy orientations. Combined with horizontal flips, provides D4 symmetry to the augmentation group. |

### D. 90° Rotation

| Property | Value |
|---|---|
| Experiment | `rotate90` |
| Horizontal flip | Disabled |
| Vertical flip | Disabled |
| Random 90° rotation | Enabled (p=0.5) |
| Photometric jitter | Disabled |
| Loss type | `ce_dice` |
| Config file | `augmentation_experiments/rotate90/config.yaml` |
| Expected metrics | Minor improvement: macro_dice ≈ 0.588-0.592, bar_dice ≈ 0.430-0.445, bar_recall ≈ 0.295-0.325 |
| Scientific rationale | 90° rotations preserve categorical labels via nearest-neighbor interpolation. May improve robustness to galaxy orientation, though less geometrically natural for typical galaxy shapes than flips. |

### E. Combined Geometric Augmentation

| Property | Value |
|---|---|
| Experiment | `combined` |
| Horizontal flip | Enabled (p=0.5) |
| Vertical flip | Enabled (p=0.5) |
| Random 90° rotation | Enabled (p=0.5) |
| Photometric jitter | Disabled (intensity preservation critical for FITS data) |
| Loss type | `ce_dice` |
| Config file | `augmentation_experiments/combined/config.yaml` |
| Expected metrics | Potential synergistic improvement: macro_dice ≈ 0.590-0.595, bar_dice ≈ 0.440-0.460, bar_recall ≈ 0.310-0.340 |
| Scientific rationale | Combined effect of all three geometric transforms. May provide synergistic improvement over individual transforms. Photometric jitter excluded to preserve five-band FITS intensity relationships. |

## 2. Image-Mask Synchronization Verification

The augmentation pipeline has been verified to apply identical spatial transformations to both images and masks:

**Test Results**: 
- DualRandomHorizontalFlip: Flips image, mask, and validity mask horizontally ✅
- DualRandomVerticalFlip: Flips image, mask, and validity mask vertically ✅
- DualRandomRotate90: Rotates by 90° increments (k ∈ {1,2,3}) ✅
- Pixel-level alignment maintained at all times ✅

**Key Implementation Detail**: Every transform in `src/preprocessing/augmentation.py` applies identical geometric operations to the image, segmentation mask, and optional validity mask so that pixel-level alignment is maintained at all times.

## 3. Astronomical Awareness

### Why Geometric Augmentations Are Appropriate

| Transform | Astronomical Justification |
|---|---|
| Horizontal flip | Galaxy orientation is arbitrary in the sky; flipping is physically meaningful |
| Vertical flip | Same as horizontal; arbitrary orientation |
| 90° rotation | galaxy images are not necessarily circular, but 90° increments are discrete and safe; preserves categorical labels via nearest-neighbor interpolation |
| Photometric jitter | **EXCLUDED**: FITS intensity information must be preserved; band calibration is scientifically meaningful |

### Intensity Preservation

- **No photometric augmentation** in D13.4: Brightness, contrast, and color jitter would alter the physical meaning of the five-band FITS data
- Five-band relationships (g,r,i,z,y) must remain scientifically meaningful
- Only geometric transforms (flips, rotations) are applied, which preserve all intensity information

## 4. Experiment Hierarchy and Expected Outcomes

Based on the D9.1 baseline (macro_dice=0.587, bar_dice=0.432, bar_recall=0.296):

| Augmentation | Expected Macro Dice | Expected Bar Dice | Expected Bar Recall | Key Consideration |
|---|---|---|---|---|
| `no_aug` (baseline) | 0.587 | 0.432 | 0.296 | Reference; clipped weights [1.0348, 0.25, 0.25, 1.0] cause bar-arms confusion |
| `hflip` | ~0.588-0.592 | ~0.435-0.450 | ~0.300-0.330 | Minor improvement from doubled dataset diversity |
| `vflip` | ~0.588-0.592 | ~0.435-0.450 | ~0.300-0.330 | Minor improvement similar to hflip |
| `rotate90` | ~0.588-0.592 | ~0.430-0.445 | ~0.295-0.325 | Rotation provides different diversity profile |
| `combined` | ~0.590-0.595 | ~0.440-0.460 | ~0.310-0.340 | Potential synergistic effect of all three transforms |

## 5. Interaction with Loss Functions

Augmentation effects may interact with loss function choice:

| Augmentation | ce_dice | focal_dice | tversky_ce | combined |
|---|---|---|---|---|
| `no_aug` | Baseline | Hard-example mining | FN-penalizing | Synergistic 0.5/0.5/1.0 |
| `hflip` + loss | Minor improvement | Potential synergistic | Potential synergistic | Potential synergistic |
| `combined` + loss | Potential improvement | Potential improvement | Potential improvement | Full optimization |

## 6. Non-Negotiable Constraints

- **No photometric augmentation**: Astronomical intensity information must be preserved
- **Synchronized transforms**: Same operation on image and mask (already verified)
- **Nearest-neighbor interpolation**: For categorical masks (already implemented)
- **Ignore index 255 preserved**: Validity masks maintain 255 as ignore marker
- **Frozen D4 splits**: Never modify
- **Sequential execution**: No parallel GPU experiments
- **Seed 42**: For reproducibility