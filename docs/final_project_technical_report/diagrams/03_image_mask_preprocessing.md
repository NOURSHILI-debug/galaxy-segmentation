# Figure 3 — Image and Mask Preprocessing

The default reported profile is **E0**: per-band percentile clipping followed by
min-max scaling, with a deterministic fill for invalid pixels. The mask is
decoded to training IDs and never normalised.

```mermaid
flowchart TD
  subgraph IMAGE["Image branch (5 bands)"]
    I0["load_image_fits()<br/>5 x [208, 208] float32"]
    I1["valid_mask = finite in every selected band"]
    I2["For each band independently:<br/>lo = percentile(valid, 0.5)<br/>hi = percentile(valid, 99.5)<br/>y = (clip(x, lo, hi) - lo) / (hi - lo)"]
    I3["Degenerate band: hi not greater than lo maps to zeros"]
    I4["Invalid pixels filled with invalid_fill = 0.0"]
    I5["image tensor [5, 208, 208] float32<br/>finite, mostly in [0, 1]"]
  end

  subgraph MASK["Mask branch"]
    M0["load_mask_fits()<br/>raw integer mask [208, 208]"]
    M1["RAW_TO_TRAINING_ID<br/>0 to 255 ignore<br/>1 to 0 Core<br/>2 to 1 Bar<br/>3 to 2 Arms<br/>4 to 3 Stars"]
    M2["mask tensor [208, 208] int64<br/>values in {0,1,2,3,255}"]
  end

  subgraph AUG["Training-only augmentation"]
    A0{"split == train and<br/>strategy != no_aug ?"}
    A1["Geometric ops applied identically<br/>to image, mask, valid_mask<br/>hflip / vflip / rot90"]
    A2["Photometric ops applied to image only<br/>brightness / contrast / gamma / noise"]
    A3["Per-sample generator seed:<br/>augmentation_seed + index * 1000003"]
  end

  I0 --> I1 --> I2 --> I3 --> I4 --> I5
  M0 --> M1 --> M2
  I5 --> A0
  M2 --> A0
  A0 -- yes --> A1 --> A2 --> A3
  A0 -- no --> BATCH["collate_galaxy_batch()<br/>image [B,5,208,208]<br/>mask [B,208,208]<br/>valid_mask [B,208,208]"]
  A3 --> BATCH
```

## Fixed operation order

`PreprocessingConfig` enforces the order:

```text
background -> asinh -> normalize -> contrast
```

`None` disables a stage. The active `configs/preprocessing.yaml` profile enables
only `normalize` with `lower_percentile: 0.5` and `upper_percentile: 99.5`.

| Profile | Enabled stages | Used in reported run |
|---|---|---|
| E0 | percentile normalisation | Yes (D8, D9A, D9.1) |
| E1 | background + normalisation | No |
| E2 | signed asinh + normalisation | No |
| E3 | normalisation + CLAHE | No (requires OpenCV) |
| E4 | all four | No |

## Why percentile normalisation

Astronomical flux is heavy-tailed: bright stars and cores can dominate a plain
min-max rescale, while faint arms occupy a narrow low-intensity range. Clipping
to the 0.5th and 99.5th percentiles makes the scale robust to outliers. The
operation is deterministic, per image, per band, and never reads the mask, so it
cannot leak label information.
