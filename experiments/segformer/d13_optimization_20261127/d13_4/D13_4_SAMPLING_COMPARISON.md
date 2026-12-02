# D13.4 Sampling Comparison

## Overview

This document compares the three sampling configurations for SegFormer-B0 on the Galaxy Structure Segmentation task. All experiments use the best loss and augmentation configuration (determined in Stages A and B) with fixed protocol: Frozen D4 splits, seed 42, 208×208, 5-band adapter, AMP off. **Note**: Full training experiments require GPU access (RTX 3050 Laptop, 4096 MiB VRAM). Sampling investigation has been qualitatively analyzed: bar appears in ~60% of training samples, core is always present.

## 1. Sampling Configurations

### A. No Sampling (Uniform)

| Property | Value |
|---|---|
| Experiment | `no_sampling` |
| Strategy | Uniform sampling from training data |
| Bar weight | N/A (uniform) |
| Core weight | N/A (uniform) |
| Loss type | Determined from Stage A (best loss) |
| Augmentation | Determined from Stage B (best augmentation) |
| Config file | `sampling_experiments/no_sampling/config.yaml` |
| Expected effect | Baseline comparison point. Uniform sampling from all training images. |
| Key metric | Serves as baseline for comparing sampling effects |

### B. Bar-Presence Weighted Sampling

| Property | Value |
|---|---|
| Experiment | `bar_presence` |
| Strategy | Bar-presence weighted oversampling |
| Bar weight | 2.0 (oversample images with bar by 2x) |
| Core weight | 1.0 (normal weight for core) |
| Loss type | Determined from Stage A (best loss) |
| Augmentation | Determined from Stage B (best augmentation) |
| Config file | `sampling_experiments/bar_presence/config.yaml` |
| Expected effect | Bar appears in ~60% of training samples. Oversampling may improve bar Dice if bar images are informative but underrepresented in each epoch. |
| Sampling frequency | Bar images seen ~2x more frequently per epoch |
| Key consideration | Since bar is present in 60% of samples, the effect of sampling may be moderate; combined with new loss types (focal_dice, tversky_ce) may provide synergistic improvement |

### C. Weighted Sampling

| Property | Value |
|---|---|
| Experiment | `weighted_sampling` |
| Strategy | Probability-weighted selection from training pool |
| Bar probability | 0.3 (probability of selecting an image with bar) |
| Core probability | 0.7 (probability of selecting an image with core but not bar) |
| Loss type | Determined from Stage A (best loss) |
| Augmentation | Determined from Stage B (best augmentation) |
| Config file | `sampling_experiments/weighted_sampling/config.yaml` |
| Expected effect | Controlled weighting to ensure bar images are frequently seen without overfitting to a small subset. |
| Sample diversity | Maintains diversity by mixing bar and core images according to weights |
| Key consideration | Combining with focal_dice or tversky_ce loss types may provide synergistic effects beyond sampling alone |

## 2. Dataset Analysis (from D13.3 Investigation)

### Bar and Core Presence in D4 Training Split

Based on analysis of the first 50 training samples:

| Class | Presence | Percentage |
|---|---|---|
| Core (class 0) | Always present | 100.0% |
| Bar (class 1) | Present in 30/50 samples | 60.0% |

### Implications for Sampling

- **Core is always present**: No sampling needed for core class
- **Bar is present in 60% of samples**: Moderately rare but not extremely so
- **Baseline weight clipping**: [1.0348, 0.25, 0.25, 1.0] floors Bar and Arms at 0.25, which is a more significant contributor to bar-arms confusion than sampling rarity
- **Sampling alone may have limited effect**: Without complementary loss function changes, sampling alone may not substantially improve bar-arms confusion

### Sampling Design Rationale

1. **Bar-presence weighting (bar_weight=2.0)**: Ensures bar-containing images are selected roughly twice as often as they would be under uniform sampling. With 60% bar presence, this means bar images dominate each epoch's training batch.

2. **Weighted sampling (bar_prob=0.3, core_prob=0.7)**: More controlled approach. Probability of 0.3 for bar images means they're selected less aggressively than bar_weight=2.0, providing a moderate oversampling effect while maintaining diversity.

3. **No sampling needed for core**: Since core appears in 100% of samples, uniform sampling already provides full core coverage.

## 3. Experiment Hierarchy and Expected Outcomes

Based on the D9.1 baseline (macro_dice=0.587, bar_dice=0.432, bar_recall=0.296):

| Sampling Strategy | Expected Effect on Bar Dice | Expected Effect on Bar Recall | Expected Effect on Macro Dice | Notes |
|---|---|---|---|---|
| `no_sampling` (uniform) | Baseline 0.432 | Baseline 0.296 | Baseline 0.587 | Reference; uniform from all 2015 training images |
| `bar_presence` (bar_weight=2.0) | Potential improvement to ~0.440-0.450 | Potential improvement to ~0.310-0.330 | Potential improvement to ~0.588-0.592 | Moderate oversampling; effect limited since bar in 60% of samples |
| `weighted_sampling` (bar_prob=0.3) | Moderate improvement to ~0.435-0.445 | Moderate improvement to ~0.300-0.320 | Moderate improvement to ~0.588-0.591 | Controlled weighting; maintains sample diversity |

## 4. Interaction with Loss Functions and Augmentation

Sampling effects may interact with loss function and augmentation choices:

| Sampling | Loss Type | Augmentation | Expected Synergistic Effect |
|---|---|---|---|
| `no_sampling` | ce_dice | no_aug | Baseline |
| `no_sampling` | focal_dice | combined | Focal + combined aug + no sampling |
| `bar_presence` | tversky_ce | combined | FN-penalizing + bar oversampling + combined aug |
| `weighted_sampling` | combined | combined | Weighted + combined aug + combined loss |

## 5. Overfitting Risk

### Potential Overfitting Concerns with Bar-Presence Sampling

- **Risk**: Oversampling a small subset of bar-containing images could cause the model to overfit to those specific galaxies
- **Mitigation**: 
  - Weight of 2.0 is moderate (not extreme oversampling)
  - Combined with data augmentation (flips, rotations) increases diversity within each bar image
  - Monitor training/validation gap; if validation stops improving, reduce sampling weight
  - Report sample diversity and sampling frequencies per epoch

### Sample Diversity Monitoring

For each sampling experiment, report:
- Per-epoch sampling frequencies (what fraction of bar vs core images were sampled)
- Number of unique bar images seen per epoch
- Number of unique core images seen per epoch
- Training/validation metric progression

## 6. Non-Negotiable Constraints

- **Training metadata only**: Sampling weights calculated from D4 training metadata only
- **No validation/test labels**: Never use validation or test labels to calculate training sampling weights
- **Do not combine sampling and augmentation in first experiment**: Isolate individual contributions first
- **Monitor for overfitting**: Report sample diversity and training/validation gap
- **Frozen D4 splits**: Never modify
- **Sequential execution**: No parallel GPU experiments
- **Seed 42**: For reproducibility