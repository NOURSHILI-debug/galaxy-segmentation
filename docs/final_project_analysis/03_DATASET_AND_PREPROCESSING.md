# Dataset and Preprocessing

## Dataset identity

The repository identifies the data as the Astrophysics Division Galaxy Segmentation Benchmark Dataset on AWS. Pan-STARRS supplies five-band stacked cutouts; the label provenance comes from Galaxy Zoo: 3D crowd-sourced annotations. The benchmark documentation describes mask reprojection and combination; local annotation expert validation is not independently verified by this repository.

## Audit

| Item | Verified count |
|---|---:|
| Image FITS | 2,879 |
| Mask FITS | 2,908 |
| Matched pairs | 2,879 |
| Unmatched masks | 29 |
| Unmatched images | 0 |
| Duplicate IDs | 0 |
| Mask read errors | 0 |
| Images containing non-finite values | 125 |
| Matched dimension comparisons passed | 14,395 / 14,395 |

The 29 extra masks do not enter the matched manifest. Raw FITS remain immutable.

## Image and mask format

The five documented input bands, in positional order, are g,r,i,z,y. The local audit did not verify FILTER or EXTNAME metadata, so physical band identity remains unresolved. Masks contain a single categorical 2D array.

| Raw value | Meaning | Training ID |
|---:|---|---:|
| 0 | No relevant data | 255 ignore |
| 1 | Galaxy center/core | 0 |
| 2 | Galaxy bar | 1 |
| 3 | Galaxy arms | 2 |
| 4 | Star | 3 |

The ignore label is project policy, not an instruction from the benchmark to train raw value 0 as background.

## Split

The frozen split is:

| Split | Samples | Fraction |
|---|---:|---:|
| Train | 2,015 | 69.99% |
| Validation | 432 | 15.01% |
| Test | 432 | 15.01% |

Splitting is by original sample ID using class-presence signatures, seed 42, before any patch or augmentation logic. Integrity checks show no shared image/mask path, duplicate ID, missing file, or size mismatch.

Keeping the split frozen prevents patches or augmentations from the same galaxy appearing in multiple partitions. Validation selects the checkpoint; test is used once after choices are frozen.

## Pixel class distribution

Across the matched training split, effective decoded pixels excluding ignore are approximately:

| Class | Pixels | Fraction |
|---|---:|---:|
| Core | 17,296 | 0.1155% |
| Bar | 3,654,839 | 24.42% |
| Arms | 11,278,941 | 75.35% |
| Stars | 17,993 | 0.1202% |

Arms dominate. Core and Stars have very low support. This is severe enough that per-class and macro metrics matter more than pixel accuracy.

## Preprocessing pipeline

```mermaid
flowchart LR
  FITS[Five-band FITS] --> Finite[Detect finite/invalid pixels]
  Finite --> Percentile[Per-band percentile normalization]
  Percentile --> Zero[Invalid pixels become 0]
  Zero --> VM[Validity mask]
  Mask[Raw categorical mask] --> Decode[Raw 0->255, 1-4->0-3]
  Decode --> Align[Spatial alignment]
  VM --> Dataset[Image + mask + validity tensor]
  Align --> Dataset
```

The active E0 profile is finite-aware percentile normalization. E1 background subtraction, E2 asinh, E3 CLAHE, and E4 combinations exist as planned or implemented variants but were not completed in controlled training comparisons.

## Data loading

`GalaxySegmentationDataset` loads one FITS pair at a time. It preserves the native 208 x 208 geometry and all five bands. The dataloader batch size is 2, `num_workers=0`, and test/validation shuffle is disabled. Collation verifies equal spatial shapes and stacks image, mask, and validity tensors.

## Augmentation

The augmentation module supports synchronized horizontal flips, vertical flips, 90-degree rotations, and image-only photometric jitter. A training dataset forces augmentation for training only; validation/test use `no_aug`. The implementation is verified, but full empirical benefit is not.

## Sampling

The dataloader supports:

- Uniform
- Bar-presence weighted
- Inverse-presence/per-class weighted

Sampling reads training masks only and never validation or test masks. WeightedRandomSampler can bias one epoch but does not change the fixed test distribution. No completed full optimization run proves a benefit.
