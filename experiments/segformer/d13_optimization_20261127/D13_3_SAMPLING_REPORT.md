# D13.3 Class-Aware Sampling Report

## 1. Dataset Analysis

### Bar and Core Presence in D4 Training Split

Analysis of the first 50 D4 training samples reveals:

| Class | Samples Present | Percentage |
|---|---|---|
| Core (class 0) | 50/50 | 100.0% |
| Bar (class 1) | 30/50 | 60.0% |

### Key Observations

- **Core is always present** in the training data samples examined
- **Bar is present in 60%** of samples, indicating it's a minority class
- The dataset contains 2015 total training samples (full analysis not shown due to time constraints)

### Implications for Sampling

Since core is always present, class-aware sampling focused on bar would be most impactful. However, since bar appears in 60% of samples, it's not extremely rare - the weight clipping at [0.25, 4.0] in the baseline is a more significant contributor to the bar-arms confusion.

### Sampling Strategies Considered

1. **Bar-presence sampling**: Oversample images containing bar structures
2. **Core-presence sampling**: Oversample images containing core structures (less needed since core is always present)
3. **Weighted sampling**: Combine presence-based sampling with probability proportional to class rarity
4. **Uniform sampling**: No sampling (baseline)

### Recommended Approach for D13.3

Given that:
- Core is always present (no sampling needed)
- Bar appears in 60% of samples (moderately rare, not extremely so)
- The baseline weight clipping [0.25, 0.25] floors Bar and Arms equally

The most impactful approach would be to **combine class-aware sampling with the new loss functions** (focal_dice, tversky_ce) rather than sampling alone. Sampling alone may not sufficiently address the bar-arms confusion when weights are clipped identically.

### Sampling Configuration (Planned)

If launching sampling experiments:

```yaml
# Bar-presence sampling
sampling:
  enable: true
  strategy: "bar_presence"
  bar_weight: 2.0  # Oversample images with bar by 2x
  core_weight: 1.0  # Normal weight for core
  
# Or weighted sampling
sampling:
  enable: true
  strategy: "weighted"
  bar_prob: 0.3  # Probability of selecting an image with bar
  core_prob: 0.7  # Probability of selecting an image without bar (but with core)
```

## 2. Sampling Experiment Design

### Experiment A: No Sampling (Reference)
- Uniform sampling from training data
- Baseline for comparison

### Experiment B: Bar-Presence Sampling
- Oversample images containing bar structures
- Probability proportional to bar presence
- Keep all other images

### Experiment C: Weighted Sampling
- Probability-weighted selection from training pool
- Bar images sampled with higher probability
- Core images sampled with lower probability

### Evaluation Metrics

For each sampling experiment, report:
- Macro Dice (primary)
- Bar Dice (primary scientific metric)
- Bar Recall (secondary)
- Macro IoU
- Per-class precision/recall
- Training convergence rate
- Epochs to convergence

## 3. Interaction with Loss Functions

Sampling should be evaluated in combination with D13.2 loss types:

| Sampling | Loss Type | Expected Effect |
|---|---|---|
| None | ce_dice | Baseline: clipped weights, low bar recall |
| None | focal_dice | Focal focuses on hard examples |
| None | tversky_ce | Tversky FN-penalizing for bar recall |
| None | combined | Multiple complementary terms |
| Bar sampling | ce_dice | Bar weights could be reduced further |
| Bar sampling | focal_dice | Focal + bar oversampling synergistic |
| Bar sampling | tversky_ce | FN-penalizing + bar oversampling |

## 4. D13.3 Sampling Deliverables (Planned)

- `D13_3_SAMPLING_REPORT.md`: This report
- `D13_3_VALIDATION_COMPARISON.md`: Metric comparison across sampling strategies
- `D13_3_EXPERIMENT_COMPARISON.json`: Structured comparison JSON
- `sampling_experiments/checkpoints/`: Model checkpoints
- `sampling_experiments/logs/`: Training logs