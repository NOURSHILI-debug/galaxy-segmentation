# Figure 4 — SegFormer-B0 Architecture and Tensor Flow

The implementation uses a pretrained MiT-B0 encoder and a **custom**
SegFormer-style MLP decoder. It is not a byte-for-byte copy of the official
SegFormer decode head.

```mermaid
flowchart TB
  IN["Input image<br/>[B, 5, 208, 208] float32"]
  AD["FiveToThreeConvAdapter<br/>Conv2d 5 to 3, kernel 1, bias<br/>Kaiming-uniform init<br/>[B, 3, 208, 208]"]
  ENC["Pretrained MiT-B0 encoder<br/>nvidia/mit-b0<br/>4 hierarchical stages"]

  S1["Stage 1<br/>[B, 32, H/4, W/4]<br/>52 x 52 for H=W=208"]
  S2["Stage 2<br/>[B, 64, H/8, W/8]<br/>26 x 26"]
  S3["Stage 3<br/>[B, 160, H/16, W/16]<br/>13 x 13"]
  S4["Stage 4<br/>[B, 256, H/32, W/32]<br/>about 6 x 6 to 7 x 7"]

  P1["Linear 32 to 256"]
  P2["Linear 64 to 256"]
  P3["Linear 160 to 256"]
  P4["Linear 256 to 256"]

  R["Bilinear resize every projection<br/>to stage-1 grid 52 x 52"]
  C["Concatenate<br/>[B, 1024, 52, 52]"]
  F["Fusion Conv2d 1024 to 256, kernel 1<br/>BatchNorm2d 256<br/>GELU<br/>Dropout2d p=0.1"]
  H["Prediction head<br/>Conv2d 256 to 4, kernel 1<br/>[B, 4, 52, 52] logits"]
  UP["Bilinear upsample<br/>[B, 4, 208, 208] raw logits"]

  IN --> AD --> ENC
  ENC --> S1 --> P1 --> R
  ENC --> S2 --> P2 --> R
  ENC --> S3 --> P3 --> R
  ENC --> S4 --> P4 --> R
  R --> C --> F --> H --> UP
```

## Decoder design notes

| Property | Value | Evidence |
|---|---|---|
| Encoder | `SegformerModel` from `transformers`, checkpoint `nvidia/mit-b0` | `src/models/segformer.py` |
| Encoder hidden sizes | `[32, 64, 160, 256]` | Read from the loaded encoder config and stored as `encoder_hidden_sizes` |
| Decoder embedding dimension | 256 | `decoder_dim=256` default and `configs/model.yaml` |
| Fusion input channels | `4 x 256 = 1024` | Concatenation of four stage projections |
| Fusion activation | GELU | `nn.GELU` |
| Dropout | `Dropout2d(0.1)` after fusion | `decoder_dropout=0.1` |
| Output | Raw logits `[B, 4, H, W]`, no softmax or argmax | `forward()` docstring and return |
| Input adapter | 1x1 Conv2d, 5 to 3, bias, Kaiming-uniform weight | `src/models/input_adapter.py` |
| Adapter parameters | 18 (`5*3` weights + `3` biases) | Derived from layer definition |

## Derived parameter count of the adapters and decoder

| Component | Parameters |
|---|---:|
| Input adapter | 18 |
| Linear 32 to 256 | 8,448 |
| Linear 64 to 256 | 16,640 |
| Linear 160 to 256 | 41,216 |
| Linear 256 to 256 | 65,792 |
| Fusion Conv2d 1024 to 256 (no bias) | 262,144 |
| BatchNorm2d 256 | 512 |
| Prediction head 256 to 4 | 1,028 |
| **Total adapter + decoder** | **395,798** |

These are arithmetic counts from the layer definitions, not a measured
`sum(p.numel())`. The total model size is dominated by the pretrained MiT-B0
encoder. The report does not claim a measured total parameter count because the
verification forward pass was interrupted and not completed.

## What is standard and what is custom

- **Standard / pretrained:** the MiT-B0 hierarchical transformer encoder and its
  ImageNet-pretrained weights.
- **Custom:** the four linear projections, resize-and-concatenate fusion,
  BatchNorm/GELU/Dropout fusion block, 1x1 classification head, and final
  bilinear upsample.
- **Engineering adaptation:** the 5-to-3 input adapter that preserves all five
  documented bands while keeping the pretrained 3-channel stem unchanged.
