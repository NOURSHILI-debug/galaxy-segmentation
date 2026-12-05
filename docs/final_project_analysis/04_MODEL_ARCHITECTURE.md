# Model Architecture

## Architecture selection

The selected architecture is SegFormer-B0 built on MiT-B0.

| Choice | Alternative | Why selected/rejected | Trade-off |
|---|---|---|---|
| SegFormer-B0 | U-Net | Implemented path, hierarchical attention, four-stage features | U-Net-style skip decoder not implemented |
| MiT-B0 | Random encoder | Genuine ImageNet-1K weights verified | Astronomical domain mismatch |
| 5->3 adapter | Discard 2 bands | Preserves all documented bands | Learned linear projection may mix bands |
| MLP decoder | SegFormer official all-MLP head | Lightweight custom implementation | It is project-style SegFormer, not the exact official segmentation head |
| 4 classes | Include ignore as class | Ignore must never be trained/evaluated | Unlabeled pixels remain excluded |

U-Net, pretrained U-Net, DeepLabV3+, and SegFormer-B1/B2 are not implemented or empirically compared. They should be described as alternatives, not completed experiments.

## Complete tensor flow

```mermaid
flowchart LR
  A[Five-band image Bx5x208x208] --> B[FiveToThreeConvAdapter]
  B --> C[Three-channel tensor Bx3x208x208]
  C --> D[MiT-B0 stage 1]
  D --> E[MiT-B0 stage 2]
  E --> F[MiT-B0 stage 3]
  F --> G[MiT-B0 stage 4]
  G --> H[Linear projections to 256]
  D --> H
  E --> H
  F --> H
  H --> I[Resize to first-stage grid]
  I --> J[Concatenate]
  J --> K[1x1 fusion, BatchNorm, GELU]
  K --> L[Dropout]
  L --> M[1x1 four-class head]
  M --> N[Bilinear upsampling]
  N --> O[Raw logits Bx4x208x208]
  O --> P[Argmax prediction Bx208x208]
```

For a 256 x 256 synthetic input, the verified stage shapes are:

| Stage | Channels | Spatial size |
|---|---:|---|
| 1 | 32 | 64 x 64 |
| 2 | 64 | 32 x 32 |
| 3 | 160 | 16 x 16 |
| 4 | 256 | 8 x 8 |

The first stage is used as the fusion target. All stage maps are bilinearly resized to it. The native 208 input has a final-stage grid smaller than 8 x 8 and is then returned to 208 x 208.

## Why SegFormer

SegFormer combines hierarchical CNN-like feature extraction with Transformer self-attention and efficient MLP mixing. It can represent local boundaries and broader galaxy morphology. The B0 variant is small enough for the available 4 GB RTX 3050 Laptop GPU and the 208 x 208 batch-2 baseline.

## MiT-B0

MiT is Mix Transformer. It has four hierarchical stages, overlapping patch embedding, Mix-FFN, efficient attention, and no positional embedding at inference. The base encoder has approximately 3.3 million parameters before the segmentation decoder. The ImageNet classification head is discarded; the pretrained base encoder weights are loaded.

## FiveToThreeConvAdapter

The adapter is `nn.Conv2d(5,3,kernel_size=1,bias=True)`. It has 18 weights and 3 biases. It is initialized with Kaiming uniform weights and uniform biases. Its role is to preserve all bands while satisfying the pretrained stem's three-channel requirement.

What we chose → learned linear projection.

Why → all five bands are documented and band discarding is scientifically unjustified without evidence.

Alternative → select g,r,i or another three-band combination.

Why not → no header-verified band ordering or astronomy ablation supports the choice.

Trade-off → preserves input information but mixes bands in one linear map and adds no spatial context beyond 1x1.

## Decoder

For each feature map, `nn.Linear(C_i,256)` is applied after permuting `[B,H,W,C]`. Each projected map is resized and concatenated into `[B,1024,H1,W1]`. A 1x1 convolution reduces it to 256, then BatchNorm, GELU, and Dropout are applied. The 1x1 prediction head emits four logits. Bilinear interpolation returns logits to input resolution.

## Model parameter count

The encoder is approximately 3.3 million parameters. The full custom model parameter count was not found in a saved model summary. It would add the 5->3 adapter, decoder projections, fusion, and head; exact counts should be computed only from a local forward/parameter print and reported afterward.

## GPU requirement

The RTX 3050 Laptop GPU has 4 GB VRAM. D10 reported only 77.6 MB peak inference allocation in that evaluation; this does not describe training peak memory. Batch size 2 and AMP off were deliberately chosen for the training baseline.
