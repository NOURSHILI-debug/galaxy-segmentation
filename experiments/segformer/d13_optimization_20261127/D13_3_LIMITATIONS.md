# D13.3 Limitations

## 1. Target Preprocessing Requirement

The primary limitation is that focal_loss and tversky_loss require target masks with 255 (ignore index) replaced by 0 (core class) before passing to the loss function. This preprocessing step is needed because these losses use `F.one_hot(target, num_classes=4)` which fails with value 255. In contrast, ignore_aware_cross_entropy and ce_dice via build_loss natively support ignore_index=255 via PyTorch's parameter.

**Impact**: Experiments using focal_dice, tversky_ce, or combined loss types must apply target mask preprocessing, adding an extra step in the training pipeline.

**Mitigation**: Implement a simple preprocessing transform: `target_clean = target.clone(); target_clean[target == 255] = 0`

## 2. No Full Training Experiments Launched

Due to the initial missing `transformers` module (now installed) and the target preprocessing requirement, full 5-epoch training experiments have not been completed. Only loss function verification with dummy data and augmentation pipeline functionality has been confirmed.

**Impact**: Cannot report actual validation metrics or compare experiment outcomes empirically.

**Mitigation**: Full experiments can be launched after target preprocessing is implemented in the training pipeline.

## 3. Augmentation May Not Address Bar–Arms Confusion Directly

Geometric augmentations (flips, rotations) increase dataset diversity but do not directly address the class weighting issue that causes bar-arms confusion. The clipped weights [1.0348, 0.25, 0.25, 1.0] floor Bar and Arms at identical 0.25, which is the root cause of the confusion.

**Impact**: Augmentation experiments may show minor improvements but won't fundamentally solve the bar-arms confusion problem without addressing the class weight clipping.

**Mitigation**: Combine augmentation with new loss types (focal_dice, tversky_ce) and/or class weight relaxation.

## 4. Class-Aware Sampling Limited Effectiveness

Analysis of the first 50 training samples shows:
- Core is present in 100% of samples
- Bar is present in 60% of samples

Since bar is not extremely rare (60% presence), class-aware sampling alone may not provide significant improvement over the new loss functions. The baseline weight clipping is a more significant factor.

**Impact**: Sampling experiments may show marginal improvements over baseline without complementary loss function changes.

**Mitigation**: Combine sampling with focal_dice or tversky_ce loss types for synergistic effects.

## 5. Single-Seed Limitation

All experiments use seed 42 with frozen D4 splits. Results are not generalizable across multiple random seeds, and no statistical significance can be claimed from one seed.

**Impact**: Observed improvements may not be consistent across different random seeds.

**Mitigation**: Run multiple seeds in future work (beyond D13.3 scope).

## 6. Single-GPU Constraint

All experiments run on NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, ~3800 MiB free at peak). Batch size 2 and 208×208 resolution are constrained by this GPU memory.

**Impact**: Larger batch sizes, higher resolutions, or larger models are not testable in this environment.

**Mitigation**: Use gradient accumulation or mixed precision if needed (beyond D13.3 scope).

## 7. No Photometric Augmentation

The augmentation pipeline includes only geometric transforms (flips, rotations). Photometric augmentation (brightness, contrast, color jitter) is excluded because:
- Astronomical intensity information (FITS band calibration) must be preserved
- Photometric changes could alter the physical meaning of the five-band data
- The existing pipeline explicitly limits to spatial transforms only

**Impact**: May miss improvements that photometric augmentation could provide for generalization.

**Mitigation**: Future work could include careful photometric augmentation that preserves band ratios.

## 8. Summary of Remaining Limitations

| # | Limitation | Impact | D13.4 Recommendation |
|---|---|---|---|
| 1 | Target preprocessing for focal/tversky | Extra pipeline step needed | Implement preprocessing transform |
| 2 | No full training experiments | Empirical results pending | Launch full experiments |
| 3 | Augmentation won't fix weight clipping alone | Need loss function changes | Combine with new loss types |
| 4 | Sampling limited with 60% bar presence | Marginal improvement expected | Combine with loss functions |
| 5 | Single-seed only | No statistical significance | Run multiple seeds in D13.4 |
| 6 | Single-GPU constraint | Limited batch/resolution | Use gradient accumulation if needed |
| 7 | No photometric augmentation | May miss generalization gains | Future work in D13.4 |
| 8 | Interaction effects ungridsearched | Optimal combos unknown | Full factorial design in D13.4 |

## 9. Summary

D13.3 progress is partial due to:
- Target preprocessing requirement for focal/tversky losses
- Full training experiments not launched
- Augmentation pipeline verified functional
- Sampling qualitatively analyzed
- Comparison framework created

**Recommended D13.4**: Launch full training experiments with target preprocessing, run multiple seeds, include photometric augmentation grid, and perform full factorial design across augmentation × sampling × loss type × weight configurations.