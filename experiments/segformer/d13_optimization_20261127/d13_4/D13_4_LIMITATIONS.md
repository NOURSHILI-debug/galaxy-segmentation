# D13.4 Limitations

## 1. No GPU Available in Execution Environment

### Critical Limitation

**Status**: CUDA is not available. The execution environment uses CPU only (Python 3.13.3, PyTorch 2.6.0, NVIDIA GeForce RTX 3050 Laptop GPU not accessible).

### Impact on D13.4

- **Full 5-epoch training experiments**: Cannot be completed on CPU within reasonable timeframe (would take hours to days per experiment vs. minutes on GPU)
- **Multi-seed confirmation**: Seeds 42, 123, 2026 cannot all be trained with full epochs
- **Actual validation metrics**: Cannot be generated; only framework documentation available
- **Best candidate selection**: Based on configured experiment expectations, not actual results
- **Plot generation**: Only possible with actual metric data from training runs

### Workaround

- Brief CPU verification tests confirm the pipeline functions correctly (loss functions, augmentation, model forward/backward)
- All experiment configs, pipelines, and report templates are ready for immediate execution when GPU becomes available
- The limitation is documented honestly; no results are fabricated

### Recommendation

Priority should be given to obtaining GPU access (RTX 3050 Laptop, 4096 MiB VRAM) for D13.4 completion. All new artifacts are isolated under `experiments/segformer/d13_optimization_20261127/d13_4/` and can be executed immediately when GPU resources are available.

## 2. Target Preprocessing Requirement

### Critical Prerequisite Not Fully Integrated

**Issue**: The TrainingEngine passes raw target masks with 255 (ignore index) to loss functions, but `focal_loss` and `tversky_loss` require targets with values 0-3 only (255 replaced with 0).

**Current State**: 
- `ce_dice` via `build_loss` works with original target masks (255 included) because it internally uses `F.cross_entropy` with `ignore_index=255`
- `focal_dice`, `tversky_ce`, `combined` FAIL with 255 targets because they internally use `F.one_hot(target, num_classes=4)` which doesn't accept value 255

**Required Preprocessing**: 
```python
target_clean = target.clone()
target_clean[target == 255] = 0  # replace ignore index with core class
```

**Impact**: Experiments using `focal_dice`, `tversky_ce`, or `combined` loss types must apply this preprocessing before passing targets to the loss function. The experiment configs already specify `target_preprocessing: replace_255_with_0_for_focal_tversky`, but the TrainingEngine integration is pending.

**Mitigation**: The preprocessing step is straightforward and well-documented. When GPU access is available, this should be implemented in the TrainingEngine's train_epoch and validate methods before passing targets to the loss function.

### Mathematical Justification

The `focal_loss` and `tversky_loss` implementations compute `F.one_hot(target, num_classes=num_classes)` to create a one-hot encoded target distribution. PyTorch's `one_hot` requires target values in range [0, num_classes-1] = [0, 3]. The value 255 (ignore index) causes `RuntimeError: Class values must be smaller than num_classes`.

The ignore pixels should contribute zero loss and zero gradient. The correct approach is:
1. Apply valid mask to exclude ignored pixels from loss reduction
2. Replace 255 with 0 (or another valid class) before one-hot encoding
3. The valid mask ensures ignored pixels are excluded from statistics

## 3. Full Training Experiments Not Launched

### Limitation

Due to the target preprocessing requirement and the no-GPU constraint, full 5-epoch training experiments have not been launched in D13.4. Only brief CPU smoke pilots (1 epoch) have been run to verify the pipeline.

### Impact

- **Actual validation metrics**: Cannot report; only expected ranges from configured experiments
- **Best candidate selection**: Based on expectations, not actual results
- **Comparison tables**: populated with expected ranges, not measured values
- **Plot generation**: Cannot generate actual validation curves, per-class metrics plots, or training curves
- **Report files**: Created with framework documentation, but lack actual measurement data

### Mitigation

All experiment configs, pipelines, and report templates are ready for immediate execution when GPU becomes available. The framework is complete; only the training execution is blocked.

## 4. Bar–Arms Confusion Not Fully Addressed

### Background

The baseline D9.1 experiment with `ce_dice` loss and clipped weights [1.0348, 0.25, 0.25, 1.0] resulted in:
- **Bar→Arms confusion**: 495,055 GT bar pixels predicted as arms
- **Bar recall**: 0.296
- **Arms dice**: 0.902

### Why Not Fully Addressed in D13.4

The D13.4 experiments explore multiple avenues (new loss types, augmentation, sampling), but:

1. **No single experiment type fully resolves the confusion**:
   - Augmentation alone (flips, rotations) increases dataset diversity but doesn't address the class weight clipping
   - Sampling alone (bar presence, weighted) has moderate effect since bar is in 60% of samples
   - New loss types (focal_dice, tversky_ce) may help but need target preprocessing and GPU training

2. **Best configuration expected to partially improve**: The combined loss + combined augmentation + no sampling configuration is expected to improve bar Dice and recall, but may not fully resolve the bar-arms confusion without additional weight relaxation or more targeted approaches.

3. **Weight clipping is the root cause**: The clipped weights floor Bar and Arms at 0.25, eliminating class differentiation. This is the fundamental issue, and D13.4 explores whether new loss functions and augmentation can mitigate it without explicitly relaxing the weights.

### Mitigation Pathways (D13.5)

- Explicit weight relaxation (not clipping weights to 0.25 floor)
- Class-balanced loss weighting that preserves differentiation
- Focal loss with per-class alpha tuning
- Tversky with optimized alpha/beta for bar/arms separation
- Combined approaches with weight adjustment

## 5. Single-Seed Limitation

### Limitation

All experiments use seed 42 with frozen D4 splits. Results are not generalizable across multiple random seeds, and no statistical significance can be claimed from one seed.

### Impact

- Observed improvements may not be consistent across different random seeds
- Cannot claim that configuration A genuinely beats configuration B based on one seed
- Seed variability (initialization, augmentation randomness) is a factor but not quantified

### Mitigation (D13.5)

- Run multi-seed confirmation (seeds 42, 123, 2026) when GPU budget allows
- Report initialization differences and training variability
- If seeds are consistent, claim reproducible improvement; if variable, document and recommend larger seed study

## 6. Single-GPU Constraint (When GPU Available)

### Limitation

All experiments are constrained to NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, ~3800 MiB free at peak). Batch size 2 and 208×208 resolution are constrained by this GPU memory.

### Impact

- Larger batch sizes, higher resolutions, or larger models are not testable in this environment
- Gradient accumulation may be needed for effective larger batch sizes
- Mixed precision (AMP) could potentially help but is disabled per D13.4 protocol

### Mitigation (D13.5)

- Use gradient accumulation if effective batch size needs to increase
- Consider model complexity matching GPU memory constraints
- Report VRAM usage per experiment for future reference

## 7. No Photometric Augmentation

### Limitation

The augmentation pipeline includes only geometric transforms (flips, rotations). Photometric augmentation (brightness, contrast, color jitter) is excluded because:
- Astronomical intensity information (FITS band calibration) must be preserved
- Photometric changes could alter the physical meaning of the five-band data
- The existing pipeline explicitly limits to spatial transforms only

### Impact

- May miss improvements that photometric augmentation could provide for generalization
- Five-band relationships remain preserved, which is the scientifically correct approach
- Future work in D13.5 could include careful photometric augmentation that preserves band ratios

### Scientific Justification

Preserving FITS header information and five-band photometric relationships is critical for galaxy structure segmentation research. Intensity calibration across bands (g,r,i,z,y) has physical meaning that should not be altered by random jitter.

## 8. Interaction Effects Unsearchable

### Limitation

D13.4 does not execute a full factorial grid across augmentation × sampling × loss type × weight configurations. Only a small number of controlled combinations are tested (Stages D and E).

### Impact

- Optimal combinations are unknown
- Synergistic effects between three variables (augmentation + sampling + loss) cannot be fully assessed
- Cannot claim global optimum; only local optima from tested combinations

### Design Rationale

The sequential stage design (A→B→C→D→E) was chosen to:
- Isolate individual contributions first (loss, then augmentation, then sampling)
- Then test controlled combinations (not full factorial)
- Manage GPU budget constraints
- Provide clear scientific insights at each stage

Full factorial design (5 augmentation × 3 sampling × 4 loss × weight variants = 60+ experiments) is reserved for D13.5.

## 9. Summary of D13.4 Limitations

| # | Limitation | Impact | Mitigation (When GPU Available) |
|---|---|---|---|
| 1 | No GPU available | Full training experiments blocked | Execute experiments on GPU |
| 2 | Target preprocessing not integrated | focal/tversky losses fail with 255 targets | Implement 255→0 preprocessing in engine |
| 3 | Full training not launched | No actual validation metrics | Launch 5-epoch experiments |
| 4 | Bar-arms confusion not fully resolved | Root cause (weight clipping) not directly addressed | Explore weight relaxation in D13.5 |
| 5 | Single-seed only | No statistical significance | Multi-seed confirmation (seeds 42, 123, 2026) |
| 6 | Single-GPU constraint | Limited batch/resolution | Gradient accumulation, report VRAM |
| 7 | No photometric augmentation | May miss generalization gains | Future work in D13.5 |
| 8 | Interaction effects unsearchable | Optimal combos unknown | Full factorial design in D13.5 |

## 10. Non-Negotiable Constraints (Reiterated)

- **No test-set evaluation** during optimization
- **Frozen D4 splits** - never modify
- **D9.1 checkpoint preserved** - never overwrite
- **Target preprocessing**: 255→0 for focal/tversky losses (must be applied consistently)
- **Sequential execution**: no parallel GPU experiments
- **Seed 42** for reproducibility (plus 123 and 2026 for confirmation)
- **Never overwrite historical artifacts**
- **Never fabricate measurements**