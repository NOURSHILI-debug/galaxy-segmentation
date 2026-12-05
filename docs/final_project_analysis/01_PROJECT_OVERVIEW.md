# Project Overview

## Problem and scientific motivation

Galaxy morphology is a multiscale visual problem: the galaxy center, bar, spiral arms, and foreground stars occupy pixels within a shared astronomical image. Manual annotation is labor-intensive and ambiguous, especially at faint boundaries. Pixel-wise semantic segmentation asks the model to assign one of four labels to every spatial location, preserving morphology and boundary information.

The project uses the NASA Galaxy Segmentation benchmark with Pan-STARRS imaging and Galaxy Zoo: 3D-derived labels. It is supervised learning: each matched FITS image has a categorical target mask.

## Classification versus segmentation

- Image classification cannot locate structures.
- Object detection predicts boxes, not morphology.
- Instance segmentation distinguishes repeated objects, but the classes here are overlapping spatial regions rather than repeated instances.
- Semantic segmentation is appropriate because Core, Bar, Arms, and Stars are pixel classes.

## Original and current objective

The original objective was a frozen SegFormer-B0 pipeline and controlled astronomy-preprocessing comparison. The actual implemented objective is more specific: fine-tune pretrained MiT-B0 to segment 208 x 208 five-band galaxy images into four pixel classes, evaluate with Dice/IoU and per-class metrics, and analyze Bar failure.

## Chronology from repository evidence

```mermaid
timeline
  title Repository evolution
  2026-11-10 : Repository scaffold and README
  2026-11-15 : Dataset/mask and augmentation implementation
  2026-11-16 : Initial SegFormer and MiT-B0 verification
  2026-11-17 : SegFormer architecture implementation
  2026-11-23 : FITS, dataset adapter, and split integration
  2026-05-23 : D8 five-band adapter pilot
  2026-11-24 : D9.1 clean baseline and D10 test evaluation
  2026-11-26 : D11/D12 visualization and comparative analysis
  2026-11-27 : D13 loss, augmentation, and sampling framework
  2026-12-02 : Final status audit and 5D sampling artifacts
```

The out-of-order date 2026-05-23 belongs to D8 artifacts rather than the later Git commits. It should be reported only as the artifact timestamp.

## Major phases

| Phase | Evidence | Status |
|---|---|---|
| D1-D5 data loading/splits | FITS loader, manifest, decoder, split CSVs | Verified |
| D3 preprocessing | E0-E4 config and implementation | Implemented; baseline E0 used |
| MiT-B0 verification | 192/192 encoder weights loaded | Verified |
| SegFormer architecture | Four-stage encoder and MLP decoder | Implemented |
| D8 5->3 pilot | Two epochs, 208 x 208 | Verified pilot |
| D9.1 baseline | Five epochs, clean run | Verified |
| D10 test | One independent test pass | Verified |
| D11 visualization/inference | Examples, overlays, synthetic FITS | Verified |
| D12 comparative analysis | D8-D11 documentation | Completed |
| D13 optimization | Loss/augmentation/sampling code and configs | Infrastructure only |

## Key engineering decisions

| Decision | Choice | Alternative | Reason | Trade-off |
|---|---|---|---|---|
| Architecture | SegFormer-B0 | U-Net/DeepLab/B1/B2 | Verified MiT-B0, 4 GB VRAM, feasible fine-tuning | Less capacity than larger variants |
| Input | 5->3 trainable adapter | Arbitrary 3-band subset | Preserves all five documented bands | Added 16 trainable parameters and a learned projection |
| Geometry | Native 208 x 208 | Resize to 256 x 256 or patching | Preserves dataset geometry and avoids invented resizing | Model handles native aspect/size directly |
| Preprocessing | E0 percentile normalization | Background/asinh/CLAHE | Baseline is stable and documented | Astronomy-aware transforms remain unevaluated |
| Checkpoint selection | Validation macro Dice | Test selection or last epoch | Prevents test-set tuning | Depends on a 432-image validation split |
| Loss | Weighted CE + Dice | Unweighted CE or overlap-only loss | Combines pixel supervision and region overlap | Clipped weights weakly differentiate Bar/Arms |

## Scientific challenges

- Long, faint structures are spatially ambiguous.
- Arms dominate pixel counts.
- Core and Stars have extremely small pixel support.
- Raw 0 is unlabeled rather than a confirmed background class.
- Citzen/volunteer masks may contain boundary and overlap ambiguity.
- Five-band identity is documented positionally, not header-verified.
- A single GPU with 4 GB VRAM limits batch size and model capacity.

## Actual contribution

The project is not merely a pretrained-model wrapper. Its implementation contributions include FITS and mask contracts, five-band adaptation, synchronized preprocessing and augmentation, ignore-aware losses, count-based evaluation, deterministic splits, checkpointing, reproducibility metadata, inference, and visual error analysis.
