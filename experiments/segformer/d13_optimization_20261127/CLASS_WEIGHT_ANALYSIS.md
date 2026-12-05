# D13.2 Class Weight Analysis

## 1. Root Cause Analysis

The baseline D9.1 experiment used clipped class weights `[1.0348, 0.25, 0.25, 1.0]` derived from training-effective pixel counts. The clipping range `[0.25, 4.0]` floors both Bar and Arms at 0.25, eliminating any class-differentiation signal. This is the primary contributor to the observed Bar–Arms confusion.

### Raw Class Weights (before clipping)

| Class | Pixel Count (Training) | Raw Weight | Clipped Weight |
|---|---|---|---|
| Core (0) | 17,293 | 1.0348 | 1.0348 |
| Bar (1) | 3,654 | 0.00490 | 0.25 |
| Arms (2) | 1,128 | 0.00159 | 0.25 |
| Star (3) | 17,895 | 1.0 | 1.0 |

### Weight Computation Method

The weights are computed via `compute_class_weights_from_counts` with mode `inverse_frequency`:

1. Count effective training pixels per class: `[17293, 3654361, 11275263, 17895]`
   - Note: Core and Star have small counts; Bar and Arms have very small counts
2. Median of nonzero counts: ~3,654,361 (dominated by the large Arms count)
3. Divide median by each class count: `median / count_c`
4. Clip to `[0.25, 4.0]`: floors Bar and Arms at 0.25

The raw weights before clipping are:
- Core: 1.0348 (17293 → median/17293 ≈ 1.035)
- Bar: 0.00490 (3654 → median/3654 ≈ 0.0049)
- Arms: 0.00159 (1128 → median/1128 ≈ 0.0016)
- Star: 1.0 (17895 → median/17895 ≈ 0.204, clipped to 1.0 since 0.204 < 0.25)

### The Problem

After clipping: `[1.0348, 0.25, 0.25, 1.0]`

- Bar and Arms have **identical weights** (0.25)
- The weight ratio Bar/Arms = 1.0 (no differentiation)
- The model receives no signal to distinguish between bar and arms pixels
- This contributes to ~495,055 GT bar pixels being predicted as arms

## 2. Experiment Class-Weight Strategies

### Strategy 1: Existing Clipped Weights [1.0348, 0.25, 0.25, 1.0]

- **Pros**: Simple; proven in D9.1; training stable
- **Cons**: Bar and Arms both floor at 0.25; no class differentiation; contributes to bar-arms confusion; bar recall 0.296
- **Used in**: Baseline `ce_dice` experiment

### Strategy 2: Inverse-Frequency with Wider Clipping

- **clip_min**: 0.1 (instead of 0.25)
- **clip_max**: 4.0 (same)
- **Expected raw weights**: [1.0348, ~0.082, ~0.042, 1.0]
- **After clipping**: [1.0348, 0.082, 0.042, 1.0]
- **Pros**: Differentiates Bar from Arms (0.082 vs 0.042, ratio ~2:1)
- **Cons**: Still may not be strong enough; may affect other classes; requires experimentation
- **Not yet tested**

### Strategy 3: Inverse-Square-Root Weighting

- **Formula**: `w_c = 1 / sqrt(count_c / total_pixels)` or `w_c = median / sqrt(count_c)`
- **clip_min**: 0.1, **clip_max**: 5.0 (wider range)
- **Expected**: Naturally differentiates rare classes without extreme values
- **Pros**: Smoother weighting; avoids the floor effect of linear inverse-frequency
- **Cons**: Requires validation; may need tuning of clip range
- **Not yet tested**

### Strategy 4: Effective-Number Weighting (Cui et al.)

- **Formula**: `w_c = (1 - beta) / (1 - beta^n_c)` where `beta = 0.9999` and `n_c` is the number of samples per class
- **Pros**: theoretically grounded; handles long-tailed distributions well
- **Cons**: Complex; requires validation; may not address the specific bar/arms confusion
- **Not yet tested**

### Strategy 5: Bar-Focused Weighting Strategy

- **Approach**: Manually set Bar weight higher than Arms, e.g., `[1.0348, 0.5, 0.25, 1.0]` or `[1.0348, 0.75, 0.25, 1.0]`
- **Rationale**: Explicitly up-weight bar class to counteract low recall
- **Pros**: Directly addresses the bar recall problem; easy to understand and reproduce
- **Cons**: May over-emphasize bar at expense of arms; requires careful tuning; not data-driven
- **Not yet tested** (but recommended as D13.3 follow-up)

## 3. Documented Weighting Policy for D13.2 Experiments

### Critical: Class weights applied exactly once per intended component

| Experiment | CE Weights | Dice Weights | Focal Alpha | Policy |
|---|---|---|---|---|
| `ce_dice` | `[1.0348, 0.25, 0.25, 1.0]` | `[1.0348, 0.25, 0.25, 1.0]` (via class_weights param) | N/A | Both CE and Dice receive same weights (D9.1 behavior; documented as contributing to confusion) |
| `focal_dice` | N/A (CE not used) | present_only (averages over present classes) | configurable (separate from Dice) | No double weighting; focal alpha separate from Dice weighting |
| `tversky_ce` | `[1.0348, 0.25, 0.25, 1.0]` (if ce_weight > 0) | 0.0 (Dice omitted; Tversky replaces it) | N/A | Weights only on CE component; Tversky has no class weighting |
| `combined` | `[1.0348, 0.25, 0.25, 1.0]` in CE term | present_only in Dice term | configurable (focal_alpha) | **Critical**: weights applied exactly once per component. Documented to avoid accidental double weighting. |

### Weight Application per Experiment

#### `ce_dice` (baseline)
- `ignore_aware_cross_entropy` receives `class_weights` → used in `F.cross_entropy(weight=weight)`
- `dice_loss` receives `class_weights` → weights applied as renormalized per-class weights on selected classes
- **Result**: Both terms get the same weights [1.0348, 0.25, 0.25, 1.0] → double weighting of bar/arms

#### `focal_dice`
- Focal loss uses `focal_alpha` (not class_weights) for per-class scaling
- Dice uses `present_only=True` → averages only over classes with positive GT support
- Class_weights set to `null` → no class weighting passed to dice_loss
- **Result**: No double weighting; focal alpha and Dice present_only serve distinct purposes

#### `tversky_ce`
- `ignore_aware_cross_entropy` receives `class_weights` if ce_weight > 0 → used in CE term
- Dice omitted entirely (Tversky replaces it)
- Tversky has no class_weights parameter; alpha/beta control FN/FP trade-off
- **Result**: Weights only on CE component; Tversky FN-parameter targets bar recall

#### `combined`
- CE term: `ignore_aware_cross_entropy` with `class_weights` → weights applied once
- Dice term: `dice_loss` with `class_weights` → but present_only handles class averaging; weights still "present" in the call but effect is via present_only
- Focal term: `focal_loss` with `focal_alpha` → separate from class_weights
- **Result**: Weights applied exactly once per component; fixed coefficients 0.5/0.5/1.0

## 4. Recommendations for D13.3

1. **Test bar-focused weighting**: `[1.0348, 0.5, 0.25, 1.0]` or `[1.0348, 0.75, 0.25, 1.0]` in combination with new loss types
2. **Test inverse-square-root weighting**: smoother than inverse-frequency; may avoid the floor effect
3. **Test effective-number weighting**: theoretically grounded for long-tailed distributions
4. **Document weight provenance**: always compute from training split only; never use validation or test counts
5. **Avoid double weighting**: the documented policy of applying weights exactly once per component is critical
6. **Combine weight strategies with loss modulation**: e.g., bar-focused weights + focal loss alpha, rather than weights alone<>