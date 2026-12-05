# Engineering Contributions and Limitations

## Engineering contributions

### 1. Dataset and provenance

- Audited 2,879 images and 2,908 masks.
- Built a manifest and explicit 29-mask unmatched report.
- Verified matched dimensions and raw mask values.
- Documented provenance and local versus official semantics.

### 2. Mask contract

- Decoded raw 0 to ignore 255.
- Decoded raw 1-4 to IDs 0-3.
- Implemented invalid and ignore handling.
- Prevented ignore pixels from losses and metrics.

### 3. Split protocol

- Froze 2015/432/432 sample-level splits.
- Used class-presence signatures and deterministic seed 42 ordering.
- Verified no overlap and complete manifest coverage.

### 4. Five-band adaptation

- Added `FiveToThreeConvAdapter`.
- Preserved all five bands instead of arbitrary band removal.
- Kept pretrained MiT-B0 stem unchanged.

### 5. Training and evaluation

- Implemented reusable SegFormer wrapper and MLP decoder.
- Added AdamW, scheduler, gradient clipping, early stopping state, checkpointing, and validation selection.
- Added ignore-aware CE, Dice, focal, Tversky, and combined losses.
- Added count-based confusion matrices and macro/per-class metrics.

### 6. Inference and visualization

- Added prediction CLI with no-ground-truth support.
- Added 4-panel original/ground-truth/prediction/overlay visualization.
- Added D11 selected strong/moderate/difficult examples and descriptive error analysis.

### 7. Testing

The repository contains extensive tests for data alignment, preprocessing, augmentation, masks, losses, metrics, model forwarding, training engine, API behavior, and visualization. The D11 full suite report records 450 tests passing with 2 skips, while the current suite should be rerun for a live status.

## Limitations

| Limitation | Evidence | Future improvement |
|---|---|---|
| Bar/Arms confusion | 495,055 GT Bar pixels→Arms | FN-sensitive loss, boundary supervision, multi-seed study |
| Severe class imbalance | Core/Stars ~0.1% of matched train pixels | Carefully tested weights, sampling, morphology-aware data |
| Single seed | D9.1/D10 only | 3+ seeds and confidence intervals |
| Dataset-specific | One benchmark, fixed cutouts | External test from another survey |
| Annotation ambiguity | Crowdsourced masks/overlap priority | Expert-reviewed gold subset |
| Band identity | Positional order, header not verified | Header audit and physically named band ablation |
| Native resolution | 208 x 208 | Patch/context and multi-resolution comparison |
| 4 GB GPU | Small batch and B0 model | AMP, gradient accumulation, B1/B2 on larger GPU |
| No preprocessing ablation | E0 baseline only | Controlled E1-E4 experiment matrix |
| No architecture comparison | B0 only implemented | U-Net/DeepLab/B1/B2 with identical split and budget |
| D13 optimization status | Smoke/config-only evidence | Full 5-epoch and multi-seed runs |
| Reproducibility gap | Resume RNG state not saved | Save all RNG, sampler, CUDA states and package hashes |

## Scientific honesty

A measured improvement at one validation epoch is not generalization. D10 test accuracy is a fixed estimate for this split. It cannot justify a claim that the model will outperform astronomers or generalize to all galaxy surveys.

## Future work

1. Fix and verify an entirely controlled Bar-focused candidate.
2. Use multiple seeds and report uncertainty.
3. Add preprocessing and augmentation factorial comparisons.
4. Improve boundary loss and Bar/Arms disambiguation.
5. Evaluate on an independent galaxy survey.
6. Re-run test only once after the final candidate is frozen.
