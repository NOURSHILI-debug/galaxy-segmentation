# Training and Optimization

## Completed baseline configuration

| Setting | D9.1 value |
|---|---|
| Seed | 42 |
| Epochs | 5 |
| Batch size | 2 |
| Eval batch size | 2 |
| Optimizer | AdamW |
| Learning rate | 6e-5 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| AMP | False |
| Scheduler | ReduceLROnPlateau, max, factor 0.5, patience 2 |
| Minimum LR | 1e-7 |
| Preprocessing | E0 percentile normalization |
| Augmentation | No augmentation |
| Sampling | Uniform |
| Input | Five bands with 5->3 adapter |
| Loss | Weighted CE + Dice |
| Checkpoint metric | Validation macro Dice |

## D9.1 validation history

| Epoch | Train loss | Val loss | Val macro Dice | Val pixel accuracy |
|---:|---:|---:|---:|---:|
| 1 | 1.341881 | 1.171162 | 0.378154 | 0.767951 |
| 2 | 1.094629 | 1.047500 | 0.348523 | 0.773617 |
| 3 | 1.010571 | 0.928288 | 0.484203 | 0.792946 |
| 4 | 0.934025 | 0.954941 | 0.569906 | 0.808930 |
| 5 | 0.907895 | 0.905971 | 0.587218 | 0.807718 |

This is the evidence for epoch-5 checkpoint selection.

## One training iteration

```mermaid
sequenceDiagram
  participant L as DataLoader
  participant M as SegFormer
  participant V as Valid mask
  participant O as Optimizer
  L->>M: [B,5,208,208] image
  L->>M: [B,208,208] target
  M->>M: 5->3 adapter
  M->>M: Encoder + decoder logits
  M->>V: logits, target, valid_mask
  V->>O: CE+Dice effective-pixel loss
  O->>M: Backward, clip gradients, AdamW update
```

## Loss implementations

### Cross-Entropy

Ignore-aware CE replaces ignored/invalid target pixels with 255 and uses `ignore_index=255`, so F.cross_entropy excludes them.

### Dice

Soft Dice one-hots trainable target pixels, excludes ignore/invalid pixels, computes intersection and union, and averages present classes by default.

### Focal

Focal loss modulates pixel CE by `(1-p_t)^gamma` to emphasize misclassified or difficult pixels. It is implemented and tested against raw ignore targets and batch sizes.

### Tversky

Tversky generalizes overlap with separate false-positive and false-negative coefficients. Alpha=0.3 and beta=0.7 currently configure a false-negative-emphasizing candidate.

### Combined

The loss factory supports `ce_dice`, `focal_dice`, `tversky_ce`, and `combined`. Raw 255 handling has hardened tests in the current `test_losses.py`. This is implementation evidence, not optimization evidence.

## Class weights

D9.1 used `[1.0348117735499913,0.25,0.25,1.0]` for Core, Bar, Arms, and Stars. These weights were computed from the training split only and passed to CE and the loss config. Bar and Arms receive the 0.25 floor, which removes some differentiation between them. It is therefore incorrect to claim class weighting alone improved the 495,055 Bar→Arms confusion.

The D8 unweighted baseline can be compared descriptively, but D9A resume caveats prevent exact rerun claims.

## Augmentation

The augmentation module synchronizes horizontal flip, vertical flip, and 90-degree rotation across image, mask, and validity mask. Photometric jitter modifies the image only. Training dataset augmentation is configured, while val/test remain deterministic.

## Sampling

Uniform, bar-presence, and weighted strategies are implemented in the DataLoader. Weighted sampling is training-only. The available D13.5 stage runs are one epoch; uniform, bar-presence, and weighted values must not be reported as full optimization results.

## Reproducibility

Checkpoints store model state, optimizer state, scheduler state, epoch, best validation Dice, config, and metadata. They do not save Python/NumPy/Torch/CUDA RNG or DataLoader sampler state. D9A resume is therefore not an exact reproducibility guarantee.

The D9.1 clean run is the stronger baseline: uninterrupted, seed 42, five epochs, frozen split, and no test access.
