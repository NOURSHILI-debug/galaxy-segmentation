# D13.1 Loss Audit

## Current implementation (`src/training/losses.py`)
- **CE**: `ignore_aware_cross_entropy` remaps invalid pixels to `ignore_index` and calls `torch.nn.functional.cross_entropy(logits, safe_target, weight=class_weights, ignore_index=255, reduction='mean')`. Raw logits expected. Correct.
- **Dice**: multiclass soft Dice over effective valid pixels. `probs = softmax(logits)*eff_mask`; `one_hot` masked by eff. `Dice_c = (2*sum(p*y)+smooth)/(sum(p)+sum(y)+smooth)`. `present_only=True` averages only classes with `target_sum>0`. Class weights applied as renormalized weighted sum over selected classes. Correct for present-only semantics.
- **Combined**: `total = ce_weight*ce + dice_weight*dice`, defaults 1.0/1.0. Both terms receive same `class_weights`.
- **Ignore/valid handling**: `effective_valid = valid_mask & (target!=ignore_index)`. Invalid pixels do not contribute. `all_invalid_loss='error'` by default. Correct.

## Class weight audit
- Formula (`compute_class_weights_from_counts`): `median(nonzero_counts) / count_c`, clipped to `[clip_min=0.25, clip_max=4.0]`. Zero-count class gets `clip_max`.
- D9.1 training-effective counts (from provenance, valid_mask excluded): `[17293, 3654361, 11275263, 17895]`, effective 14,964,812.
- Nonzero sorted `[17293,17895,3654361,11275263]`; `torch.median` (even) returns lower middle = 17895.
- Raw weights before clip: core `17895/17293=1.0348117735499913`, bar `17895/3654361=0.0048968`, arms `17895/11275263=0.0015872`, star `1.0`.
- After clip [0.25,4.0]: `[1.0348117735499913, 0.25, 0.25, 1.0]` — **matches D9.1 exactly**.

## Findings / risks
1. **Bar/arms weight collapse**: both clipped to 0.25, so class weighting provides no bar-vs-arms discrimination despite bar being ~3.09x rarer than arms by effective pixels. This likely contributes to low bar recall / bar->arms confusion.
2. **Double application**: same class weights used in CE and Dice. Not inherently wrong, but amplifies weight-choice impact; must be documented in new experiments.
3. **No focal/tversky implementation** currently exists. Adding them requires new loss code + tests; must not change existing CE+Dice behavior.
4. **Dice present_only** is reasonable for rare classes, but if a class is absent in a batch, it gives no gradient signal for that batch. Batch size 2 with 208x208 gives decent pixel coverage; bar absent in only 1/2015 train samples.
5. **All-invalid policy** is `error` - good safety.
6. **No evidence of NaN/inf in D9.1 history** (losses finite, metrics computed).

## Recommendation for D13.2
- Keep existing CE+Dice path intact for baseline reproduction.
- Add focal/tversky as new configurable loss components with unit tests.
- Recompute class weights from training split only; evaluate alternative strategies (no-clip inverse freq, inverse sqrt, effective-number, bar-focused alpha) on **validation only**.
- Avoid applying same weights twice unintentionally; make weight application explicit per component.