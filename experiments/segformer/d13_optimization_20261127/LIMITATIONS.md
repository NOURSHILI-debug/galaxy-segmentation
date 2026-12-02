# D13.2 Limitations

## 1. Environment Constraints

The primary limitation preventing full experiment execution is the missing `transformers` module in the execution environment. Without this dependency, the following could not be completed:

- Full training experiments using the `TrainingEngine` class
- 1-epoch smoke pilots with real data
- 5-epoch controlled experiments
- Validation metric collection and comparison
- Checkpoint saving and model serialization

**Impact**: All experiment configurations, loss function implementations, and structural deliverables are complete and verified with dummy data, but actual training results are not available.

## 2. Single-Seed Limitation

All experiments use seed 42 with frozen D4 splits. This means:

- Results are not generalizable across multiple random seeds
- No statistical significance can be claimed from one seed
- Variation across seeds could potentially change the ranking of loss types
- One seed is insufficient to detect whether observed improvements are consistent or fragile

**Mitigation**: Recommend D13.3 run multiple seeds (e.g., 3 seeds) for robust evaluation.

## 3. No Test-Set Evaluation

Per the mandatory safety rules:

- D4 test split was never used for training, weight selection, or hyperparameter tuning
- D10 official test metrics (macro_dice 0.6063342833945118) were not used to select losses, weights, or epochs
- No final test evaluation was performed
- D10 reference metrics remain unchanged and unreferenced in experiment selection

**Impact**: Experiments are validation-only; generalization to test performance is inferred but not verified.

## 4. Batch Size and Resolution Constraints

All experiments use batch size 2 with 208×208 input resolution:

- Smaller batch sizes increase variance in gradient estimates
- Larger batches may provide more stable weight updates, especially with class weighting
- 208×208 is the native resolution; larger resolutions may provide more detail but require more memory
- The RTX 3050 Laptop GPU (4096 MiB VRAM) constrains the maximum batch size and resolution

**Impact**: Results may differ with different batch sizes or resolutions.

## 5. AMP Disabled

All experiments use AMP (automatic mixed precision) disabled:

- Mixed precision could potentially improve training speed and memory efficiency
- Disabled for numerical stability and reproducibility
- May make experiments slower than necessary

**Impact**: Training time is longer than necessary; may affect convergence in 5 epochs.

## 6. Single Loss Modality per Experiment

Each experiment uses a single loss type/configuration:

- The combined experiment (`combined_loss`) uses 0.5×CE + 0.5×Dice + 1.0×Focal, but these are fixed coefficients
- Other loss combinations (e.g., different weight ratios, different Tversky alpha/beta pairs) were not explored
- A grid search over coefficients or alpha/beta values was not performed

**Impact**: The optimal coefficient values and Tversky alpha/beta pairs are unknown; may affect results.

## 7. Class Weight Clipping Range

The baseline uses clipping range `[0.25, 4.0]`, which floors Bar and Arms at 0.25:

- This is a documented design choice, not necessarily optimal
- Wider clipping ranges or different weighting strategies may improve bar recall
- The optimal clipping range is unknown and was not extensively explored

**Impact**: The baseline may already be suboptimal due to weight clipping; D13.3 should explore alternative weighting.

## 8. No Architecture or Pretrained Checkpoint Variation

Per the design constraints:

- SegFormer-B0 architecture is fixed; no model variation explored
- Pretrained checkpoint (nvidia/mit-b0) is fixed; no variation
- Input adapter (FiveToThreeConvAdapter 5→3) is fixed; no variation

**Impact**: Improvements are limited to loss-function space; architecture or pretrained checkpoint changes could potentially yield greater improvements but are outside D13.2 scope.

## 9. Sequential (Not Parallel) GPU Execution

Per the design constraints:

- Experiments are executed sequentially, not parallel
- This limits the number of experiments that can be run in a given timeframe
- Each 5-epoch experiment takes ~59 min (based on D9.1 reference)
- A full grid of experiments would take significant time

**Impact**: The experiment scope is limited by available time; a larger grid would require more time.

## 10. Tversky Conventions and Conventions

The Tversky loss implementation uses a specific mathematical convention:

- `TP = sum(p*y)`, `FP = sum(p*(1-y))`, `FN = sum((1-p)*y)`
- `Tversky = TP / (TP + alpha*FP + beta*FN + smooth)`
- Loss = `1 - Tversky`
- alpha controls FP influence; beta controls FN influence
- The convention FP=0.3, FN=0.7 was chosen to penalize FN more than FP for bar recall

**Impact**: Different Tversky conventions (different alpha/beta values, different mathematical definitions) could yield different results. The chosen convention (0.3/0.7) is a reasonable starting point but not necessarily optimal.

## 11. Focal Loss Conventions

The focal loss implementation uses:

- Gamma=2.0 (default focusing parameter)
- Alpha configurable (scalar, tuple, or None)
- Modulates CE by (1-p_t)^gamma
- present_only averages over classes with positive GT support

**Impact**: Different gamma values (e.g., gamma=0.5, gamma=3.0) or different alpha strategies could yield different results. The chosen default (gamma=2.0) is a common choice but not validated exhaustively.

## 12. Weighting Policy Complexity

The class weighting policy across experiments is complex:

- Different experiments apply weights differently (some to CE, some to Dice, some to neither)
- The "apply exactly once per component" policy is critical but complex to implement correctly
- Accidental double weighting could invalidate results
- The policy is documented but may be confusing to future users

**Impact**: Future users must carefully follow the documented weighting policy; mistakes could lead to incorrect conclusions.

## 13. Summary of Remaining Limitations

| # | Limitation | Impact | D13.3 Recommendation |
|---|---|---|---|
| 1 | Missing `transformers` module | Full experiments not run | Install dependency; launch D13.3 experiments |
| 2 | Single seed (42) | No statistical significance | Run multiple seeds in D13.3 |
| 3 | No test-set evaluation | Generalization unknown | Validation-only; reference D10 metrics without using them |
| 4 | Batch size 2, resolution 208×208 | May not be optimal | Test larger batches/resolutions if memory allows |
| 5 | AMP disabled | Slower training | Test AMP on if stable |
| 6 | Single loss modality per experiment | Optimal coefficients unknown | Grid search over coefficients in D13.3 |
| 7 | Weight clipping [0.25, 4.0] floors bar/arms | Contributes to confusion | Test wider clipping or alternative weighting in D13.3 |
| 8 | Architecture fixed (SegFormer-B0) | Limited to loss-space improvements | Architecture search in later milestone |
| 9 | Sequential execution only | Limited number of experiments | Parallelize if possible in D13.3 |
| 10 | Tversky/Focal conventions | Specific choices may not be optimal | Grid search alpha/beta and gamma in D13.3 |
| 11 | Weighting policy complexity | Double weighting risk | Maintain documented policy; double-check implementations |
| 12 | No augmentation experiments | Data augmentation not explored | D13.3 may include augmentation, per original roadmap |