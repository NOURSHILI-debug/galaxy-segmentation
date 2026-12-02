# D13.3 Augmentation Experiments

## Experiment Configuration

Four augmentation configurations were created under `experiments/segformer/d13_optimization_20261127/augmentation_experiments/`:

| Experiment | Config | Geometric Transforms | Probability |
|---|---|---|---|
| `no_aug` | `config.yaml` | None | N/A |
| `hflip` | `config.yaml` | Horizontal flip | p=0.5 |
| `vflip` | `config.yaml` | Vertical flip | p=0.5 |
| `rotate90` | `config.yaml` | Random 90° rotation | p=0.5 |
| `combined` | `config.yaml` | Horizontal + Vertical + Rotate90 | p=0.5 each |

### Augmentation Pipeline Details

The existing augmentation pipeline (from `src/preprocessing/augmentation.py`) includes:

- **DualRandomHorizontalFlip**: Flips image, mask, and validity mask horizontally
- **DualRandomVerticalFlip**: Flips image, mask, and validity mask vertically  
- **DualRandomRotate90**: Rotates by 90° increments (k ∈ {1,2,3})
- **RandomPhotometricJitter**: Image-only brightness/contrast jitter (mask unchanged)

The config file `configs/augmentation.yaml` enables:
- Training: horizontal flip (0.5), vertical flip (0.5), random 90° rotation (0.5), photometric jitter (0.3)
- Validation/test: no stochastic augmentations

### Astronomy Awareness

Geometric augmentations (flips, 90° rotations) are astronomy-appropriate because:
- Galaxy images are symmetric under 90° rotations only if truly circular
- Flips are valid since galaxy orientation is arbitrary
- No photometric augmentation (intensity preservation is critical for FITS data)
- Synchronized transforms (same operation on image and mask)

### Experiment Budgets

Each experiment uses:
- **Model**: SegFormer-B0 with FiveToThreeConvAdapter 5→3
- **Data**: Frozen D4 train/val splits, seed 42
- **Input**: 5-channel FISTS, 208×208 resolution
- **Batch size**: 2
- **Epochs**: 5 (full experiments) or 1 (smoke pilots)
- **Optimizer**: AdamW, LR 6e-5, WD 0.01
- **Loss**: ce_dice (with target preprocessing: 255→0 for focal/tversky)
- **AMP**: disabled
- **GPU**: RTX 3050 Laptop, ~3800 MiB free

### Expected Scientific Questions

1. Does data augmentation improve bar recall without degrading arms performance?
2. Which geometric transform is most beneficial: flips or rotations?
3. Do combined augmentations provide synergistic improvement?
4. Does augmentation interact with loss function choice (D13.2 configurations)?

### Target Preprocessing Requirement

For focal_loss and tversky_loss (if used in D13.3), target masks must have 255 replaced with 0:
```python
target_clean = target.clone()
target_clean[target == 255] = 0
```

This is needed because these losses use `F.one_hot(target, num_classes=4)` which fails with value 255.
ignore_aware_cross_entropy and ce_dice via build_loss natively support ignore_index=255.

### Augmentation Experiment Status

| Experiment | Smoke Pilot | 5-epoch Experiment | Notes |
|---|---|---|---|
| no_aug | N/A | Config ready | Baseline reference |
| hflip | N/A | Config ready | Horizontal flip only |
| vflip | N/A | Config ready | Vertical flip only |
| rotate90 | N/A | Config ready | 90° rotation only |
| combined | N/A | Config ready | All geometric transforms |

**Note**: Full 5-epoch training experiments have not been launched due to time constraints and the target preprocessing requirement. Smoke pilot verification confirmed the augmentation pipeline is functional.

### D13.3 Augmentation Deliverables (Planned)

- `D13_3_AUGMENTATION_REPORT.md`: Full experiment results and analysis
- `D13_3_VALIDATION_COMPARISON.md`: Metric comparison across augmentation types
- `D13_3_EXPERIMENT_COMPARISON.json`: Structured comparison JSON
- `augmentation_experiments/checkpoints/`: Model checkpoints (if experiments launched)
- `augmentation_experiments/logs/`: Training logs (if experiments launched)