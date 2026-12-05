# 02 — Computer Vision Foundations

This document explains the computer-vision and astronomical-imaging concepts
needed to understand the project. It is written so that a reader with basic
machine-learning knowledge can follow the design choices in the rest of the
report.

---

## 1. Semantic segmentation

Semantic segmentation assigns a class label to every pixel of an image:

```text
input:  X in R^(C x H x W)
output: M in {0, ..., K-1}^(H x W)
```

Unlike image classification, which returns one label per image, segmentation
preserves spatial structure. This matters for galaxies because the scientific
question is not only "does this galaxy have a bar?" but "which pixels belong to
the bar, the arms, the core, and which pixels are foreground stars?"

The project uses **four trainable classes plus an ignore label**:

| Training ID | Class | Raw mask value |
|---:|---|---:|
| 0 | Galaxy center or core | 1 |
| 1 | Galaxy bar | 2 |
| 2 | Galaxy arms | 3 |
| 3 | Star | 4 |
| 255 | Ignore / no relevant data | 0 |

Raw value `0` is **not** a background class. It is excluded from the loss and
from the metrics. This is a deliberate benchmark decision, not an oversight.

### 1.1 One-hot and logits

For a pixel with class `c`, a one-hot target is a vector with 1 at position `c`
and 0 elsewhere. A segmentation network usually outputs **logits**
`z in R^K`, one real value per class. The predicted class is

```text
y_hat = argmax_k z_k
```

and the softmax converts logits to a probability distribution:

```text
p_k = exp(z_k) / sum_j exp(z_j)
```

The model in this project returns raw logits, not probabilities. Softmax is
applied only where probabilities are needed, such as the saved
`class_probabilities.npy` inference output.

### 1.2 Why pixel accuracy is not enough

Consider a test set where 78% of pixels are arms. A model that predicts "arms"
everywhere would achieve 78% pixel accuracy while completely failing to
segment cores, bars, and stars. This is why the project reports **per-class
Dice and IoU**, **macro averages**, and the **confusion matrix**. Pixel accuracy
is reported as a secondary summary, never as the main evidence.

---

## 2. Astronomical FITS data

### 2.1 What FITS is

FITS (Flexible Image Transport System) is the standard file format in astronomy.
A FITS file is a sequence of **HDUs** (Header/Data Units):

- the first HDU is usually the primary header,
- subsequent HDUs can contain image arrays, tables, or metadata.

Each image HDU has a header describing the data and a multidimensional array.
The project's image files contain **five 2D image HDUs**, one per photometric
band. The mask files contain **one integer 2D image HDU**.

### 2.2 Bands

The documented positional band order is:

```text
g, r, i, z, y
```

These correspond to optical filters from blue-green (`g`) through near-infrared
(`y`). Different bands emphasise different physical structures and different
stellar populations.

**Critical caveat:** the repository records

```python
BAND_ORDER_IS_HEADER_VERIFIED = False
```

The FITS headers do not contain verified `FILTER`, `EXTNAME`, or `BUNIT`
metadata that would prove which HDU is which band. The order `g, r, i, z, y` is
the documented positional order, not a header-verified physical identity. Any
physical interpretation of individual bands must carry this caveat.

### 2.3 Flux, sky subtraction, and negative values

Astronomical images are measurements of **flux**. After sky subtraction, a
pixel can legitimately be negative. A plain min-max rescale to `[0, 1]` would
therefore be inappropriate and would also be dominated by bright outliers.
The project uses percentile clipping instead (see Section 4).

### 2.4 Non-finite pixels

FITS images can contain `NaN` or infinite values from bad pixels, saturation,
or processing. The loader preserves non-finite values and builds a boolean
`valid_mask` that is `True` only where **every selected band** is finite. The
preprocessing pipeline then fills invalid pixels deterministically with `0.0`.
This prevents `NaN` from contaminating the loss or the metrics.

---

## 3. Class imbalance

The dataset is extremely imbalanced. Training-split pixel totals are:

| Class | Pixels | Share of effective pixels |
|---|---:|---:|
| Core | 17,293 | 0.12% |
| Bar | 3,654,361 | 24.42% |
| Arms | 11,275,263 | 75.35% |
| Star | 17,895 | 0.12% |
| **Total** | **14,964,812** | **100%** |

Two consequences follow.

1. **A model can minimise average loss by ignoring rare classes.** Predicting
   arms almost everywhere is cheap under unweighted cross-entropy.
2. **Metrics must be per-class and macro-averaged.** A high pixel accuracy can
   hide total failure on core, bar, and star.

The project addresses imbalance with:

- class-weighted cross-entropy,
- a Dice term that is computed per class,
- macro-Dice model selection,
- optional weighted sampling,
- per-class reporting.

None of these fully solves the problem, as the bar recall of 0.296 shows.

---

## 4. Preprocessing foundations

### 4.1 Percentile normalisation (E0)

For one band `x`, let `V` be the set of finite valid pixels. Define

```text
lo = percentile(V, 0.5)
hi = percentile(V, 99.5)
y  = (clip(x, lo, hi) - lo) / (hi - lo)
```

Properties:

- output is finite and lies in `[0, 1]` for finite inputs,
- extreme outliers are clipped rather than allowed to dominate,
- each band is scaled independently, preserving relative structure within a band,
- the transform is deterministic and uses no dataset-wide statistics,
- if `hi <= lo` (constant band), the band maps to zeros.

Percentile normalisation is a robust alternative to standardisation when the
distribution is heavy-tailed and when negative values are physically meaningful.

### 4.2 Background subtraction (E1)

Background estimation removes a smooth sky level before normalisation. It is
implemented as a configurable stage but was **not used** in the reported run.

### 4.3 Signed asinh stretch (E2)

The inverse hyperbolic sine compresses bright values while preserving the sign
and approximating linear behaviour near zero:

```text
asinh(x / b) = ln(x / b + sqrt((x / b)^2 + 1))
```

This is common in astronomy because it compresses a very large dynamic range
without discarding faint structure. It is implemented but not used in the
reported run.

### 4.4 Contrast enhancement (E3)

CLAHE (contrast-limited adaptive histogram equalisation) is available through
OpenCV. The code raises an explicit error if OpenCV is unavailable. It was not
used in the reported run.

### 4.5 Profile composition (E0-E4)

| Profile | Stages |
|---|---|
| E0 | normalise |
| E1 | background + normalise |
| E2 | asinh + normalise |
| E3 | normalise + contrast |
| E4 | background + asinh + normalise + contrast |

The fixed order is

```text
background -> asinh -> normalize -> contrast
```

and cannot be reordered.

---

## 5. Data augmentation

Augmentation is a regularisation technique that creates transformed versions of
training samples. The project implements:

- **Geometric:** horizontal flip, vertical flip, 90-degree rotation.
- **Photometric:** brightness, contrast, gamma, and noise.

Geometric operations are applied identically to the image, the mask, and the
validity mask, so pixel-level alignment is maintained. Photometric operations
touch only the image, because changing brightness must not change the label.

Augmentation is applied **only to the training split** and only when the
strategy is not `no_aug`. The reported D9.1 run used `no_aug`. Therefore no
claim is made that augmentation improves this task; that ablation was not run.

---

## 6. Convolutional and transformer segmentation models

### 6.1 CNN segmentation

Classic segmentation networks such as U-Net use an encoder-decoder of
convolutions:

- the encoder downsamples to increase receptive field,
- the decoder upsamples and combines skip features,
- skip connections preserve fine spatial detail.

CNNs have strong local inductive biases: locality, translation equivariance,
and weight sharing. They work well with limited data.

### 6.2 Vision transformers

A vision transformer splits an image into patches, embeds each patch, and
applies self-attention:

```text
Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V
```

Self-attention can model long-range dependencies, which is useful when a
structure spans a large part of the image. The cost grows quadratically with
the number of tokens, which is expensive for high-resolution segmentation.

### 6.3 SegFormer

SegFormer is a segmentation architecture designed around a **hierarchical
transformer encoder** (MiT) and a lightweight **MLP decoder**.

Key ideas:

1. **Hierarchical features.** The encoder produces four stages with decreasing
   spatial resolution and increasing channel width. This gives multi-scale
   features similar to a CNN feature pyramid.
2. **Overlapping patch merging.** Patch embeddings overlap to preserve local
   continuity.
3. **Efficient self-attention.** Keys and values are spatially reduced before
   attention, lowering cost at high resolution.
4. **Mix-FFN.** A feed-forward block with a depthwise convolution injects local
   information and reduces the need for positional encodings.
5. **Lightweight decoder.** Stage features are projected to a common dimension,
   resized, concatenated, fused, and classified.

The project uses the **MiT-B0** variant, the smallest in the MiT family. Its
encoder hidden sizes are `[32, 64, 160, 256]`, which keeps the model small
enough for a 4 GB laptop GPU.

**Important distinction:** the project uses a **custom** decoder inspired by
SegFormer, not the official SegFormer decode head. The encoder is the genuine
pretrained `nvidia/mit-b0` model.

---

## 7. Transfer learning

Transfer learning initialises a model with weights learned on a large source
task and adapts it to a target task. The project uses ImageNet-pretrained
MiT-B0 weights and fine-tunes them on galaxy segmentation.

Why it helps:

- low-level features such as edges, blobs, and textures transfer across domains,
- the model starts from a useful representation instead of random noise,
- convergence is faster on a small target dataset.

Why it is not automatic:

- astronomical images have different statistics from natural images,
- five bands do not match the three-channel pretrained stem,
- the target labels are sparse and imbalanced.

The project handles the channel mismatch with a learnable 1x1 convolution that
maps five bands to three channels before the pretrained stem. The stem itself
is unchanged. This preserves all five documented bands instead of arbitrarily
discarding two.

### 7.1 Freezing vs fine-tuning

| Mode | Encoder weights | Trainable parameters | Used |
|---|---|---|---|
| Feature extraction | Frozen | Adapter + decoder | Supported, not reported |
| Full fine-tuning | Updated | Entire model | **Yes, D9.1** |

No controlled comparison between the two modes exists in the repository.

---

## 8. Loss functions

### 8.1 Cross-entropy

For a pixel with target class `c` and logits `z`:

```text
CE = -log( softmax(z)_c )
```

With class weights `w_c` and ignore index 255:

```text
L_CE = (1 / |E|) * sum_{(h,w) in E} w_{y(h,w)} * CE(h,w)
```

where `E` is the effective pixel set. Ignored and invalid pixels are excluded
from both the numerator and the normalisation.

### 8.2 Dice loss

For class `c`, with predicted probability `p_c` and binary target `g_c`:

```text
Dice_c = (2 * sum(p_c * g_c) + smooth) / (sum(p_c) + sum(g_c) + smooth)
L_Dice = 1 - mean_{c in present classes} Dice_c
```

Dice directly optimises overlap and is less dominated by the vast majority
class than plain cross-entropy. The project combines CE and Dice:

```text
L = w_CE * L_CE + w_Dice * L_Dice
```

with both weights equal to 1.0 in the reported run.

### 8.3 Focal loss

Focal loss multiplies cross-entropy by `(1 - p_t)^gamma` to focus on hard
examples:

```text
FL = -alpha_t * (1 - p_t)^gamma * log(p_t)
```

The code implements focal loss, but it is **not part of the reported final
run**. The report does not claim that focal loss improves results.

### 8.4 Tversky loss

Tversky loss generalises Dice with separate false-positive and false-negative
weights:

```text
Tversky = TP / (TP + alpha * FP + beta * FN)
```

It is useful when recall of a rare class matters more than precision. It is
implemented but not part of the reported final run.

### 8.5 Class weights in this project

Class weights are computed from **training-split pixel counts only** using an
inverse-frequency rule with median normalisation and clipping to `[0.25, 4.0]`.
The resulting weights for D9.1 are:

```text
[1.0348117735499913, 0.25, 0.25, 1.0]
```

Bar and arms both hit the lower clip of 0.25. This is a documented design
choice, but it also means the two most confused classes receive the same
weight. Whether this contributes to bar-arm confusion is a **hypothesis**, not
a proven cause. No ablation isolating the clipping range was run.

---

## 9. Evaluation metrics

All metrics are computed from a global confusion matrix accumulated over the
split. Let `TP_c`, `FP_c`, `FN_c` be counts for class `c`.

### 9.1 Dice

```text
Dice_c = 2 * TP_c / (2 * TP_c + FP_c + FN_c)
```

Dice ranges from 0 (no overlap) to 1 (perfect overlap). It is equivalent to F1
for binary segmentation.

### 9.2 Intersection over Union

```text
IoU_c = TP_c / (TP_c + FP_c + FN_c)
```

IoU is stricter than Dice and is standard in segmentation benchmarks.

### 9.3 Precision and recall

```text
Precision_c = TP_c / (TP_c + FP_c)
Recall_c    = TP_c / (TP_c + FN_c)
```

For the bar class, high precision with low recall means the model is
conservative: when it predicts bar it is often right, but it misses most true
bar pixels.

### 9.4 F1

```text
F1_c = 2 * Precision_c * Recall_c / (Precision_c + Recall_c)
```

For a single class, F1 equals Dice.

### 9.5 Macro averaging

```text
MacroDice = (1 / |C_present|) * sum_{c in C_present} Dice_c
```

The project uses `absent_class_policy = exclude`: classes with zero
ground-truth support are excluded from the macro average, and their undefined
per-class metrics are reported as null. This prevents a class that happens to
be absent from artificially lowering or raising the macro score. The policy is
recorded with every metric result.

### 9.6 Pixel accuracy

```text
PixelAccuracy = sum_c TP_c / |E|
```

This is the fraction of effective pixels classified correctly. It is dominated
by arms and is therefore reported only as a secondary number.

### 9.7 Confusion matrix

A `K x K` matrix where entry `(i, j)` counts pixels with ground-truth class `i`
predicted as class `j`. The diagonal is correct predictions. Off-diagonal
entries reveal systematic confusion. In this project the largest off-diagonal
entry is bar to arms: 495,055 pixels.

---

## 10. Evaluation protocol and leakage control

The project follows a strict protocol:

1. **Frozen splits.** Train, validation, and test CSV files are generated once
   and never regenerated during training.
2. **No test access during training.** D9.1 records
   `test_split_accessed: false`.
3. **Model selection on validation only.** The best checkpoint is chosen by
   validation macro Dice.
4. **One official test evaluation.** D10 evaluates the frozen checkpoint once.
5. **No tuning after test.** D10 records `tuning_performed: false`.
6. **Ignore and invalid masking.** Pixels with target 255 or invalid image data
   are excluded from loss and metrics.
7. **Count-based aggregation.** Batch metrics are not averaged; counts are
   summed before computing metrics.

This protocol does not eliminate all sources of optimism. The test set is small
(432 samples), comes from the same benchmark distribution, and was evaluated
with a single checkpoint from a single seed. It is a held-out estimate, not a
guarantee of external validity.

---

## 11. Classical computer vision versus deep learning

The repository also contains a classical CV baseline under `src/classical_cv/`
with filtering, thresholding, morphology, connected components, and watershed
components. This is useful pedagogically and as a comparison point, but it is
a separate pipeline.

The report does **not** claim that SegFormer was experimentally compared against
the classical baseline on identical splits and metrics unless such a comparison
artifact exists. The D12 comparative analysis compares SegFormer runs (D8, D9A,
D9.1, D10), not classical versus deep learning.

### 11.1 Theoretical architecture comparison

The following comparison is **conceptual**, not an experiment:

| Architecture | Strength | Weakness | Used here |
|---|---|---|---|
| U-Net | Strong local detail, data-efficient | Limited long-range context | No |
| DeepLabV3+ | Atrous multi-scale context | Heavier decoder, more tuning | No |
| SegFormer-B0 | Hierarchical transformer, lightweight decoder | Attention cost, needs pretraining | **Yes** |
| Mask2Former | Strong universal segmentation | Heavy, complex, data-hungry | No |

No claim is made that SegFormer-B0 outperforms any of these architectures on
this dataset, because no controlled architecture comparison was run.

---

## 12. Summary of foundational choices

| Design question | Choice | Justification |
|---|---|---|
| Task | 4-class semantic segmentation | Benchmark defines four structures plus ignore |
| Input | 5 bands, 208x208 | Preserve all documented bands and native geometry |
| Channel adaptation | Learned 1x1 5-to-3 adapter | Keep pretrained 3-channel stem unchanged |
| Normalisation | Per-band 0.5/99.5 percentile | Robust to astronomical outliers |
| Loss | CE + Dice | Stable gradients plus overlap optimisation |
| Imbalance handling | Class weights, macro Dice | Rare classes matter scientifically |
| Model selection | Validation macro Dice | Balanced across classes |
| Test policy | One-time evaluation | Avoid test-set overfitting |
| Reporting | Per-class + macro + confusion matrix | Pixel accuracy alone is misleading |
