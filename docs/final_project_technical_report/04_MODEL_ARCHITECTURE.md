# 04 — Model Architecture

This document describes the exact model implemented in
`src/models/segformer.py` and `src/models/input_adapter.py`, including tensor
shapes, layer types, parameter counts, and the boundary between pretrained and
custom components.

---

## 1. Architectural requirements

The model must satisfy four constraints:

1. **Five input bands.** The dataset provides five documented bands. Discarding
   two would require a defensible band-selection argument that the project does
   not have, because band identity is not header-verified.
2. **Pretrained three-channel encoder.** The MiT-B0 stem expects exactly three
   input channels.
3. **Four output classes.** Core, bar, arms, star. Raw 0 is ignore.
4. **Native 208x208 output.** The model must return logits at the input
   resolution for pixel-wise loss and metrics.

These constraints motivate the three-part design:

```text
5-band input
    -> learned 5-to-3 adapter
    -> pretrained MiT-B0 encoder
    -> custom MLP decoder
    -> 4-class logits at 208x208
```

---

## 2. High-level architecture

```text
Input: [B, 5, 208, 208]
  |
  v
FiveToThreeConvAdapter
  Conv2d(5, 3, kernel_size=1, bias=True)
  Kaiming-uniform weight init
  Output: [B, 3, 208, 208]
  |
  v
MiT-B0 encoder (pretrained nvidia/mit-b0)
  Stage 1: [B, 32,  H/4,  W/4]
  Stage 2: [B, 64,  H/8,  W/8]
  Stage 3: [B, 160, H/16, W/16]
  Stage 4: [B, 256, H/32, W/32]
  |
  v
Per-stage Linear projection to 256
  [B, 256, H_i, W_i] for i = 1..4
  |
  v
Bilinear resize to stage-1 grid (H/4, W/4)
  |
  v
Concatenate channels: [B, 1024, H/4, W/4]
  |
  v
Fusion:
  Conv2d(1024, 256, kernel_size=1, bias=False)
  BatchNorm2d(256)
  GELU
  Dropout2d(p=0.1)
  |
  v
Prediction head: Conv2d(256, 4, kernel_size=1)
  Output: [B, 4, H/4, W/4]
  |
  v
Bilinear upsample to input resolution
  Output: [B, 4, 208, 208] raw logits
```

The corresponding diagram is
[`diagrams/04_segformer_b0_architecture.md`](diagrams/04_segformer_b0_architecture.md).

---

## 3. Input adapter

### 3.1 Definition

`FiveToThreeConvAdapter` is a single 1x1 convolution:

```python
self.projection = nn.Conv2d(
    in_channels=5,
    out_channels=3,
    kernel_size=1,
    bias=True,
)
```

Weight initialisation is Kaiming-uniform; bias is uniform. The adapter is
trainable and is optimised end-to-end with the rest of the model.

### 3.2 Why a 1x1 convolution

A 1x1 convolution computes a learned linear combination of the five bands at
every pixel:

```text
out_c(h, w) = sum_{b=1}^{5} W[c, b] * x_b(h, w) + bias_c
```

for `c = 1, 2, 3`. This is the minimal learnable channel projection. It:

- preserves spatial resolution,
- mixes spectral information,
- has only 18 parameters,
- keeps the pretrained three-channel stem unchanged,
- avoids an arbitrary choice of which two bands to discard.

It does **not** claim that the learned projection corresponds to a physically
meaningful colour transform. It is an engineering adaptation.

### 3.3 Alternatives considered

| Option | Description | Chosen |
|---|---|---|
| A | Select three documented bands | No: requires defensible band-selection evidence |
| B | Learn a 5-to-3 1x1 projection | **Yes** |
| C | Other justified strategy | No |

Option B was selected for the D8 pilot and retained in D9.1.

### 3.4 Parameter count

```text
weights: 3 * 5 = 15
biases:  3
total:   18
```

---

## 4. MiT-B0 encoder

### 4.1 What is loaded

The encoder is `SegformerModel` from the Hugging Face `transformers` library,
loaded from the checkpoint `nvidia/mit-b0`:

```python
self.encoder = SegformerModel.from_pretrained(encoder_checkpoint)
```

When `pretrained=False`, the same architecture is constructed with random
weights. The reported runs use `pretrained=True`.

### 4.2 Hierarchical stages

The encoder returns four hidden states, one per stage. The code reads the
channel dimensions from the loaded config:

```python
encoder_hidden_sizes = self.encoder.config.hidden_sizes
# MiT-B0: [32, 64, 160, 256]
```

Spatial resolutions follow the standard hierarchical stride pattern:

| Stage | Channels | Spatial resolution | For 208x208 input |
|---|---:|---|---|
| 1 | 32 | `H/4 x W/4` | 52 x 52 |
| 2 | 64 | `H/8 x W/8` | 26 x 26 |
| 3 | 160 | `H/16 x W/16` | 13 x 13 |
| 4 | 256 | `H/32 x W/32` | approximately 6x6 to 7x7 |

The exact stage-4 size depends on padding behaviour in the patch embedding and
was not separately measured in this audit. The decoder does not depend on a
specific stage-4 size because it resizes every stage to the stage-1 grid.

### 4.3 Standard MiT-B0 configuration

The following values are the standard MiT-B0 configuration associated with the
`nvidia/mit-b0` checkpoint. They are listed for orientation; the authoritative
source is the loaded encoder config.

| Property | Standard MiT-B0 value |
|---|---|
| Number of stages | 4 |
| Depths | `[2, 2, 2, 2]` |
| Number of attention heads | `[1, 2, 5, 8]` |
| SR ratios | `[8, 4, 2, 1]` |
| MLP ratio | 4 |
| Hidden sizes | `[32, 64, 160, 256]` |

The report does not claim that these values were re-derived from the FITS data
or independently verified beyond the encoder config.

### 4.4 Encoder trainability

The constructor takes `encoder_trainable: bool = True`. When `True`, all
encoder parameters have `requires_grad=True`. The model also exposes:

```python
model.freeze_encoder()
model.unfreeze_encoder()
```

The reported run uses full fine-tuning, not a frozen encoder.

---

## 5. Custom MLP decoder

### 5.1 Important distinction

This decoder is **SegFormer-style**, not the official SegFormer decode head.
It shares the high-level idea but differs in details. The report should never
describe it as "the official SegFormer decoder."

### 5.2 Stage projections

Each encoder stage is projected to a common dimension of 256:

```python
self.stage_projections = nn.ModuleList([
    nn.Linear(in_ch, decoder_dim)
    for in_ch in self.encoder_hidden_sizes
])
```

| Stage | Input channels | Output channels | Parameters |
|---|---:|---:|---:|
| 1 | 32 | 256 | 8,448 |
| 2 | 64 | 256 | 16,640 |
| 3 | 160 | 256 | 41,216 |
| 4 | 256 | 256 | 65,792 |

The forward pass permutes `[B, C, H, W]` to `[B, H, W, C]`, applies the linear
layer, and permutes back.

### 5.3 Resize to a common grid

All four projections are resized to the **stage-1 resolution**:

```python
target_hw = hidden_states[0].shape[2:]
x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
```

For a 208x208 input, the stage-1 grid is 52x52. This is the highest-resolution
encoder feature map, so resizing the deeper stages up to it preserves the
finest available detail.

### 5.4 Concatenation and fusion

The four projected feature maps are concatenated along the channel dimension:

```text
[B, 256, 52, 52] x 4 -> [B, 1024, 52, 52]
```

The fusion block is:

```python
self.fusion_conv = nn.Conv2d(1024, 256, kernel_size=1, bias=False)
self.fusion_norm = nn.BatchNorm2d(256)
self.fusion_act = nn.GELU()
self.dropout = nn.Dropout2d(0.1)
```

| Layer | Configuration | Parameters |
|---|---|---:|
| Fusion convolution | 1024 to 256, 1x1, no bias | 262,144 |
| BatchNorm2d | 256 channels | 512 |
| GELU | elementwise | 0 |
| Dropout2d | p=0.1 | 0 |

### 5.5 Prediction head

```python
self.prediction_head = nn.Conv2d(256, 4, kernel_size=1)
```

This produces four logits per pixel. The head has `256 * 4 + 4 = 1,028`
parameters.

### 5.6 Upsampling

The logits are upsampled from the stage-1 grid to the original input resolution:

```python
logits = F.interpolate(
    logits, size=input_hw, mode="bilinear", align_corners=False
)
```

The model returns raw logits, not probabilities:

```text
output: [B, 4, 208, 208]
```

Softmax and argmax are applied outside the model where needed.

---

## 6. Tensor shape trace

For `B` batch size and `H = W = 208`:

| Step | Operation | Output shape |
|---|---|---:|
| Input | — | `[B, 5, 208, 208]` |
| Adapter | Conv2d 5 to 3, 1x1 | `[B, 3, 208, 208]` |
| Encoder stage 1 | MiT-B0 | `[B, 32, 52, 52]` |
| Encoder stage 2 | MiT-B0 | `[B, 64, 26, 26]` |
| Encoder stage 3 | MiT-B0 | `[B, 160, 13, 13]` |
| Encoder stage 4 | MiT-B0 | `[B, 256, ~6, ~6]` |
| Projection 1 | Linear 32 to 256 | `[B, 256, 52, 52]` |
| Projection 2 | Linear 64 to 256 + resize | `[B, 256, 52, 52]` |
| Projection 3 | Linear 160 to 256 + resize | `[B, 256, 52, 52]` |
| Projection 4 | Linear 256 to 256 + resize | `[B, 256, 52, 52]` |
| Concatenation | channel concat | `[B, 1024, 52, 52]` |
| Fusion conv | Conv2d 1024 to 256 | `[B, 256, 52, 52]` |
| BatchNorm + GELU + Dropout | elementwise | `[B, 256, 52, 52]` |
| Prediction head | Conv2d 256 to 4 | `[B, 4, 52, 52]` |
| Upsample | bilinear to input size | `[B, 4, 208, 208]` |

The GPU preflight artifact for D13.5d confirms the input and output contract:

```json
"batch_shape": [1, 5, 208, 208],
"logits_shape": [1, 4, 208, 208],
"forward_finite": true
```

---

## 7. Parameter accounting

### 7.1 Adapter and decoder

| Component | Parameters |
|---|---:|
| Input adapter | 18 |
| Stage projection 1 | 8,448 |
| Stage projection 2 | 16,640 |
| Stage projection 3 | 41,216 |
| Stage projection 4 | 65,792 |
| Fusion convolution | 262,144 |
| Fusion BatchNorm | 512 |
| Prediction head | 1,028 |
| **Total adapter + decoder** | **395,798** |

These are arithmetic counts from the layer definitions. A direct
`sum(p.numel())` verification was attempted but the forward pass was
interrupted, so the report presents them as derived counts rather than measured
totals.

### 7.2 Encoder

The MiT-B0 encoder is the dominant parameter block. The report does not state a
measured total because the same interrupted verification would be the source.
The encoder is loaded from a genuine pretrained checkpoint, and its hidden sizes
are confirmed from the loaded config.

---

## 8. Design rationale

### 8.1 Why MiT-B0

- It is the smallest SegFormer variant, suitable for a 4 GB laptop GPU.
- It provides hierarchical multi-scale features, which suit structures of
  different sizes (compact cores and stars, elongated bars and arms).
- Pretrained weights are available and load cleanly.
- The decoder is lightweight, so most capacity sits in the pretrained encoder.

### 8.2 Why not a CNN

A U-Net or DeepLabV3+ would also be reasonable. The project chose SegFormer
because the assignment focuses on transformer-based segmentation and transfer
learning. This is a design choice, not an empirical claim that SegFormer is
better on this dataset.

### 8.3 Why resize to stage 1 rather than stage 4

Using the highest-resolution stage as the fusion grid preserves more spatial
detail. The cost is memory: a 52x52 grid with 1024 channels is larger than a
6x6 or 13x13 grid. For 208x208 inputs and batch size 2, this is manageable on
the available GPU.

### 8.4 Why BatchNorm after the fusion convolution

BatchNorm stabilises training and reduces sensitivity to the scale of the
concatenated features. It is applied after the 1x1 fusion convolution and before
GELU.

### 8.5 Why Dropout2d

Dropout2d drops entire channels rather than individual pixels, which is
appropriate for convolutional feature maps. It provides regularisation without
destroying spatial coherence.

---

## 9. Output semantics

The model returns raw logits. Downstream code decides how to interpret them:

| Consumer | Operation |
|---|---|
| Training loss | Cross-entropy and Dice on logits |
| Metrics | `argmax` over the class dimension |
| Inference | Softmax for probabilities, then `argmax` for the mask |
| Visualisation | Colourised mask and overlay |

Ignored or invalid pixels are handled outside the model:

- the loss excludes them via `valid_mask` and `ignore_index=255`,
- the metrics exclude them from the confusion matrix,
- inference marks them as ignore in the output.

The model itself has no explicit ignore channel. This is intentional: ignore is
a supervision concept, not a predicted class.

---

## 10. Architecture comparison (theoretical only)

| Model | Encoder | Decoder | Pretraining | Used here |
|---|---|---|---|---|
| SegFormer-B0 (this project) | MiT-B0 hierarchical transformer | Custom MLP | ImageNet | **Yes** |
| U-Net | CNN | CNN with skips | Usually random | No |
| DeepLabV3+ | ResNet/Xception | Atrous spatial pyramid | ImageNet | No |
| Mask2Former | Swin/other | Mask transformer | ImageNet | No |

**No controlled experiment compares these architectures on this dataset.** Any
statement that SegFormer-B0 is the best choice is a design rationale, not an
empirical result.

---

## 11. Verified versus unverified model facts

| Fact | Status |
|---|---|
| Encoder is `nvidia/mit-b0` | Verified in code and config |
| Encoder hidden sizes `[32, 64, 160, 256]` | Verified from loaded config |
| Adapter is 1x1 Conv2d 5 to 3 | Verified in code |
| Adapter has 18 parameters | Derived from layer definition |
| Decoder projections are Linear layers to 256 | Verified in code |
| Fusion is Conv2d + BatchNorm2d + GELU + Dropout2d | Verified in code |
| Head is 1x1 Conv2d to 4 classes | Verified in code |
| Output is raw logits `[B, 4, H, W]` | Verified in code and preflight |
| Adapter + decoder parameter count 395,798 | Derived arithmetic, not measured |
| Exact stage-4 spatial size | Not separately measured |
| Total model parameter count | Not measured |
| Official SegFormer decoder | **Not used** |

---

## 12. What to say in a defense

> "We use the genuine pretrained MiT-B0 encoder from SegFormer-B0, but a custom
> lightweight MLP decoder rather than the official decode head. A learned 1x1
> convolution maps our five FITS bands to the three channels the pretrained stem
> expects. The decoder projects each encoder stage to 256 channels, resizes them
> to the 52x52 stage-1 grid, concatenates, fuses with a 1x1 convolution plus
> BatchNorm, GELU, and dropout, predicts four logits, and upsamples back to
> 208x208. The model returns raw logits; ignore handling happens in the loss and
> metrics, not in the model."

That statement is accurate, concise, and avoids overclaiming.
