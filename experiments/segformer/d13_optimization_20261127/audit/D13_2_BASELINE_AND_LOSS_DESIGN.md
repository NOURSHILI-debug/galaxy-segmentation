# D13.2 Baseline and Loss Design

## 1. Current Loss Implementation (`src/training/losses.py`)

### Loss functions present:
- `ignore_aware_cross_entropy`: Weighted CE with `valid_mask & (target!=ignore_index)` effective mask. Class weights applied via `weight=weight` parameter to `F.cross_entropy`.
- `dice_loss`: Multiclass soft Dice over `valid_mask & (target!=ignore_index)`. `present_only=True` averages Dice only over classes with positive GT support in the effective-pixel set. Class weights applied as renormalized per-class weights on selected classes.
- `combined_segmentation_loss`: `total = ce_weight*ce + dice_weight*dice`. Defaults 1.0/1.0. Both terms receive the same `class_weights` tuple from config.

### Class weight handling:
- `class_weights` in config → passed as `tuple[float,...]` → converted to tensor per `device`/`dtype` → used in both CE and Dice.
- D9.1 provenance: training-effective counts `[17293, 3654361, 11275263, 17895]`, effective 14,964,812.
- Weight computation (`compute_class_weights_from_counts`): median of nonzero counts → divide each count → clip to `[0.25, 4.0]`.
- Raw weights before clip: core 1.0348117735499913, bar 0.0048968..., arms 0.0015872..., star 1.0.
- After clip: `[1.0348117735499913, 0.25, 0.25, 1.0]` — bar and arms both floor at 0.25, losing any class-differentiation signal.

### Ignore/index handling:
- `ignore_index=255` throughout.
- `_validate_inputs` confirms target values are in 0..num_classes-1 or 255.
- `effective_valid = valid_mask & (target!=ignore_index)` before any loss computation.
- CE: `safe_target = target.clone(); safe_target[~eff] = ignore_index; F.cross_entropy(..., ignore_index=255, weight=weight)`.
- Dice: valid mask applied to both probs and one-hot target; `present_only` skips absent classes.

### Gradient stability:
- `combined_segmentation_loss` validates finiteness of total loss.
- `ignore_aware_cross_entropy` validates finiteness.
- `dice_loss` validates finiteness after selected-class reduction.
- Class weights clipped to [0.25,4.0] prevents extreme gradients.
- Existing D9.1 training history shows finite losses across 5 epochs.

### Reduction/normalization:
- CE: `reduction='mean'` over effective pixels.
- Dice: `1.0 - dice[selected].mean()` when `class_weights is None`, else weighted sum divided by `weights.sum().clamp_min(1e-12)`.
- Both use `mean` (not `sum`) so magnitude is batch-size independent (batch 2).

### Metric aggregation:
- Separate module `src/evaluation/metrics.py`; engine accumulates confusion matrix, then computes macro_dice, macro_iou, macro_precision, macro_recall, pixel_accuracy per validation batch.
- Macro averaging uses `absent_class_policy='exclude'` — absent classes excluded from macro mean.
- Per-class metrics respect same `valid_mask & (target!=ignore_index)` mask.

### Compatibility:
- All functions operate on raw logits `[B,C,H,W]` and integer targets `[B,H,W]` with `valid_mask`.
- `combined_segmentation_loss` returns `LossResult(total, components, effective_pixels)`.
- `build_loss` from config dict or `SegmentationLossConfig` dataclass.
- `_SegmentationLossModule` wraps for engine `train_epoch`/`validate`.

## 2. Baseline selection (D9.1 reference)
- SegFormer-B0 + FiveToThreeConvAdapter 5→3, E0 preprocessing, D4 train/val splits seed 42.
- AdamW lr 6e-5, WD 0.01, batch 2, epochs 5, ReduceLROnPlateau patience 2 factor 0.5 min_lr 1e-7.
- Loss: CE+Dice 1.0/1.0, class_weights [1.0348117735499913,0.25,0.25,1.0], dice_smooth 1e-6, present_only true, all_invalid_loss error.
- Best val macro_dice: 0.5872183223848647 (epoch 5). Official D10 test: macro_dice 0.6063342833945118.

## 3. Loss design for D13.2

### Goal: Improve bar recall / reduce bar→arms confusion without degrading arms/core/star.

### Key design principles:
1. Keep existing CE+Dice path as reference/baseline (Experiment A).
2. Add new loss types as **independently testable modules**, not monolithic changes.
3. Class weights applied **exactly once per intended component** — document to avoid double weighting.
4. Training-only provenance: weights computed from training split counts only; never validation or test.
5. All new code under `experiments/segformer/d13_optimization_20261127/`.

### Loss types to implement (phased):
- **A**: Existing weighted CE+Dice reference (confirms code path after refactors).
- **B**: Multiclass Focal Loss + Dice. Focal modulates CE by `(1-p_t)^gamma` to down-weight easy/background pixels.
  - gamma=2.0 default.
  - alpha configurable: none, inverse-sqrt train frequency, bar-focused.
- **C**: Multiclass Tversky Loss + CE. Tversky = FP/(FP+FN+TP) variant controlling FN/FP trade-off.
  - Initial configs: (alpha_FP=0.3, beta_FN=0.7) and (0.2, 0.8) to penalize FN more than FP for bar recall.
- **D**: Combined `0.5*CE + 0.5*Dice + 1.0*Focal` or `+ Tversky`, with explicit per-component class weights.

### Mathematical notes:
- Focal softmax: `p_c = softmax(logits)[c]`; `p_t = p_c if y==c else 1-p_c`; `FL = -alpha * (1-p_t)^gamma * log(p_t)`.
- Tversky: `TP = sum(p*y)`, `FP = sum(p*(1-y))`, `FN = sum((1-p)*y)`; `Tversky = (TP+smooth)/(TP + alpha*FP + beta*FN + smooth)`. Loss = `1 - Tversky`.
- Both respect `valid_mask & (target!=ignore_index)` effective-pixel mask before accumulation.
- Correct handling of absent classes (smooth fallback, zero effective pixels).

### Key design decision: Weighting policy
- **Do not** apply same class_weights tuple to both CE and Dice unless explicitly intended (D9.1 did this, documented).
- For new losses, either:
  (i) Use class_weights on the CE component only, Dice unweighted (present_only already averages over present classes).
  (ii) Apply per-component weight if designed (e.g., focal alpha separate from Dice weight).
- **Critical**: Document exactly where weights go in each experiment's config and metadata.

## 4. Experiment organization
- Each experiment: isolated dir under `experiments/segformer/d13_optimization_20261127/loss_experiments/<name>/`
- Contains: config yaml, metadata json, training history, best checkpoint, unit-test report, GPU log.
- Sequential GPU execution (no parallel experiments).
- One 1-epoch smoke pilot per new config, then 5-epoch if stable.
- Selection metric: validation macro_dice (same as D9.1).

## 5. What will NOT be done
- No test-set evaluation in D13.2.
- No automatic selection based solely on bar recall.
- No model architecture change, no pretrained checkpoint change, no split/config change.
- No loss combination beyond what is explicitly designed and unit-tested.