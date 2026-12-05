# 03 — Dataset and Preprocessing

This document describes how the galaxy data was audited, paired, split, loaded,
normalised, and augmented. All numbers are taken from repository artifacts, not
from memory or from the original benchmark documentation.

---

## 1. Dataset identity and provenance

| Property | Value |
|---|---|
| Dataset | Astrophysics Division Galaxy Segmentation Benchmark Dataset |
| Task | Pixel-level classification of galaxy structures and stars |
| Raw semantics source | Official benchmark documentation |
| Provenance URL | `https://github.com/erinleeryan/nasa_astro_aiml/blob/main/galaxysegmentation/galaxy_segmentation_data_documentation.md` |
| Recorded in | `dataset/metadata/class_mapping.json` |

The repository stores the dataset as paired FITS files:

```text
imagedata_<sample_id>.fits
maskdata_<sample_id>.fits
```

The manifest pairs them by sample ID. Files that cannot be paired are excluded
from the manifest rather than silently used.

---

## 2. FITS structure

### 2.1 Image files

Each image file must contain **exactly five data-bearing image HDUs**. The
loader enforces:

- exactly five HDUs,
- each HDU is two-dimensional,
- each HDU has a floating-point dtype,
- all five HDUs have the same spatial shape,
- no HDU is empty.

The loader returns a float32 tensor of shape `[5, H, W]` in native byte order.
It does **not** normalise, clip, or replace non-finite values. Those
responsibilities belong to the preprocessing pipeline.

### 2.2 Mask files

Each mask file contains one integer-like 2D data HDU with the same spatial
shape as the image. The audit verified:

- observed raw values: `0, 1, 2, 3, 4`,
- no non-finite mask pixels,
- no non-integer-like mask HDUs.

### 2.3 Band order caveat

The documented positional order is:

```text
g, r, i, z, y
```

The repository explicitly records:

```python
BAND_ORDER_IS_HEADER_VERIFIED = False
```

The FITS headers do not expose verified filter names. The order is therefore a
documented convention, not a header-verified physical fact. This affects any
claim about which band carries which physical information. The model still
receives five consistent channels, and the adapter learns a projection from
them; the caveat is about physical interpretation, not about tensor validity.

### 2.4 Spatial size

The native size is **208 x 208**. The project preserves it:

```yaml
spatial:
  policy: native
  original_size: [208, 208]
  prepared_size: [208, 208]
  resize: false
  pad_to: null
```

No resizing or padding is applied. SegFormer upsamples its logits back to the
input resolution, so shape compatibility does not require a fixed 224 or 256
input.

---

## 3. Mask semantics and label mapping

Raw mask values and their meanings:

| Raw value | Meaning | Training ID | Counted in loss/metrics |
|---:|---|---:|---|
| 0 | No relevant data | 255 | No |
| 1 | Galaxy center or core | 0 | Yes |
| 2 | Galaxy bar | 1 | Yes |
| 3 | Galaxy arms | 2 | Yes |
| 4 | Star | 3 | Yes |

The mapping is implemented in `src/data/mask_decoder.py` and recorded in
`dataset/metadata/class_mapping.json`.

### 3.1 Why raw 0 is ignore, not background

The benchmark defines raw `0` as "no relevant data." Treating it as a fifth
"background" class would:

- force the model to learn a class that is not scientifically meaningful,
- allow the large ignored area to dominate the loss,
- make the four structure classes harder to compare with the benchmark.

The project therefore uses `IGNORE_INDEX = 255` and `NUM_CLASSES = 4`.

### 3.2 Audit frequencies

The mask audit covers 2,908 mask records. Raw value frequencies across those
records:

| Raw value | Masks containing value | Pixel count |
|---:|---:|---:|
| 0 | 2,907 | 103,962,425 |
| 1 | 2,902 | 24,812 |
| 2 | 2,520 | 5,242,726 |
| 3 | 2,638 | 16,556,365 |
| 4 | 1,866 | 25,384 |

These are audit-wide counts, not split-specific counts. They confirm the severe
rarity of core and star pixels relative to arms.

---

## 4. Manifest construction

The manifest is built by `src/data/dataset_index.py` and audited by
`src/data/dataset_audit.py`.

### 4.1 Pairing

For each sample ID, the builder looks for an image file and a mask file. A
sample is included only if both exist and pass validation. The manifest records
relative POSIX paths, sample IDs, shapes, and integrity status.

### 4.2 Integrity checks

`validate_manifest()` checks, among other things:

- required columns are present,
- sample IDs are unique,
- image and mask paths exist,
- image and mask shapes match,
- declared shapes match the split records,
- no duplicate pairings exist.

The split summary reports that integrity checks pass.

### 4.3 Audit separation of evidence

The audit deliberately separates:

1. **Current header facts** re-derived from the dataset (file counts, HDU
   counts, shapes, dtypes),
2. **Manifest facts** (pairing, exclusions, paths),
3. **Reused pixel-level facts** from the verified `mask_audit.json` artifact,
   after checking its counts and paths against the current dataset.

If the audit artifact is missing or stale, the summary says so instead of
pretending the facts are available. This is a deliberate anti-hallucination
design.

---

## 5. Train / validation / test split

### 5.1 Frozen artifacts

| File | Rows |
|---|---:|
| `dataset/metadata/manifest.csv` | 2,879 |
| `dataset/metadata/train.csv` | 2,015 |
| `dataset/metadata/val.csv` | 432 |
| `dataset/metadata/test.csv` | 432 |
| `dataset/metadata/split_summary.json` | summary and diagnostics |

Ratios are 0.70 / 0.15 / 0.15 with seed 42.

### 5.2 Stratification method

The split is **sample-level** and uses **class-presence signature
stratification**:

1. Each sample gets a signature: the sorted set of raw trainable mask values
   that actually occur in its mask. For example, a sample with core, bar, and
   arms but no star has signature `(1, 2, 3)`.
2. Samples are grouped by signature.
3. Groups are processed smallest-first, so rare signatures are placed while all
   split capacities are still open.
4. Each group is allocated across splits in proportion to remaining capacities
   using largest-remainder apportionment.
5. Within a group, ordering is deterministic using a SHA-256 hash of
   `<seed>:<sample_id>`.

This guarantees exact global split sizes while keeping each signature's
representation close to the requested ratios.

### 5.3 What stratification does and does not guarantee

**Guarantees:**

- exact split sizes,
- deterministic assignment for a given seed and manifest,
- rare class-presence patterns are considered during allocation.

**Does not guarantee:**

- pixel-level class balance,
- that every rare class appears in every split with substantial support,
- that the test set is distributionally identical to the training set.

The split summary states this limitation explicitly.

### 5.4 Class pixel totals by split

| Split | Core | Bar | Arms | Star | Effective total |
|---|---:|---:|---:|---:|---:|
| Train | 17,293 | 3,654,361 | 11,275,263 | 17,895 | 14,964,812 |
| Validation | 3,603 | 812,660 | 2,577,979 | 3,410 | 3,397,652 |
| Test | 3,679 | 706,693 | 2,569,669 | 3,646 | 3,283,687 |

These totals explain the metric behaviour:

- arms dominate every split,
- bar is a substantial minority,
- core and star have only a few thousand pixels each,
- per-class metrics for core and star are therefore noisy.

### 5.5 Unmatched audit records

The audit contains 2,908 mask records, but the manifest contains 2,879 matched
samples. Twenty-nine audit IDs could not be matched to a manifest pair and are
explicitly listed in `ignored_unmatched_audit_ids`. They are not silently
dropped. This is an integrity strength, not a bug.

---

## 6. Dataset class and sample contract

`GalaxySegmentationDataset` in `src/data/segmentation_dataset.py` implements
`__getitem__` as follows:

1. Resolve image and mask paths from the split row.
2. Load the image with `load_image_fits()` and the mask with
   `load_mask_fits()`.
3. Verify the loaded shape matches the split record.
4. Verify image and mask shapes match.
5. Apply `preprocess_sample()` with the configured preprocessing.
6. Validate tensor types and shapes.
7. If this is the training split and augmentation is enabled, apply the
   augmentation pipeline.
8. Return a dictionary.

Returned keys:

| Key | Type | Shape / value |
|---|---|---|
| `image` | `torch.float32` | `[5, 208, 208]` |
| `mask` | `torch.int64` | `[208, 208]`, values in `{0,1,2,3,255}` |
| `valid_mask` | `torch.bool` | `[208, 208]` |
| `sample_id` | `str` | sample identifier |
| `band_indices` | `list[int]` | selected HDU indices |
| `band_names` | `list[str]` | documented band names |
| `original_shape` | `tuple` | native shape |
| `prepared_shape` | `tuple` | prepared shape |
| `augmentation` | `str` | strategy name |

The collate function stacks tensors into:

```text
image:      [B, 5, 208, 208]
mask:       [B, 208, 208]
valid_mask: [B, 208, 208]
sample_id:  list of B strings
```

### 6.1 Defensive validation

The dataset raises `DatasetContractError` if:

- the loaded shape differs from the split record,
- image and mask shapes differ,
- the processed image is not a 3D tensor,
- the mask is not 2D,
- the valid mask is not 2D,
- spatial dimensions disagree.

This turns silent data corruption into a loud failure, which is important for
reproducibility.

---

## 7. Preprocessing pipeline

### 7.1 Configuration object

`PreprocessingConfig` in `src/preprocessing/pipeline.py` is a frozen dataclass
with:

- `operation_order: [background, asinh, normalize, contrast]`,
- `invalid_fill: 0.0`,
- optional `background`, `asinh`, `normalize`, and `contrast` configs.

`None` disables a stage. The default configuration is E0.

### 7.2 Active profile

`configs/preprocessing.yaml`:

```yaml
operation_order: [background, asinh, normalize, contrast]
invalid_fill: 0.0

background: null
asinh: null
normalize:
  lower_percentile: 0.5
  upper_percentile: 99.5
contrast: null
```

This is E0: percentile normalisation only.

### 7.3 E0 mathematics

For band `x` and valid finite pixels `V`:

```text
lo = percentile(V, 0.5)
hi = percentile(V, 99.5)
y  = (clip(x, lo, hi) - lo) / (hi - lo)
```

Edge cases:

- if `hi <= lo`, the band maps to zeros,
- non-finite pixels are ignored when estimating `lo` and `hi`,
- the pipeline applies `invalid_fill = 0.0` after normalisation so the final
  tensor is fully finite,
- `0.0` is deliberately the same as the lower bound of E0 output.

### 7.4 Why the fill value is 0.0

The valid mask is carried separately, so the model and the loss can distinguish
"valid pixel with value 0" from "invalid pixel filled with 0." The fill value
does not create false supervision because invalid pixels are excluded from the
loss and metrics.

### 7.5 Determinism

All preprocessing steps are deterministic and per-image. No dataset-wide mean,
standard deviation, percentile, or histogram is fitted. This prevents
train/test leakage through preprocessing statistics.

### 7.6 Preprocessing profiles E0-E4

| Profile | Background | Asinh | Normalise | Contrast | Used in reported run |
|---|:---:|:---:|:---:|:---:|---|
| E0 | No | No | Yes | No | **Yes** |
| E1 | Yes | No | Yes | No | No |
| E2 | No | Yes | Yes | No | No |
| E3 | No | No | Yes | Yes | No |
| E4 | Yes | Yes | Yes | Yes | No |

E3 requires OpenCV. If OpenCV is unavailable, constructing the contrast config
raises an explicit error rather than silently degrading.

### 7.7 Research gap

Because only E0 was used in D8, D9A, and D9.1, the project cannot claim that
astronomy-aware preprocessing beyond percentile normalisation improves
segmentation. The E1/E2/E3/E4 implementations are available for future
controlled experiments.

---

## 8. Augmentation

### 8.1 Design

`src/preprocessing/augmentation.py` implements a synchronized pipeline:

- **geometric** transforms update image, mask, and valid mask identically,
- **photometric** transforms update only the image,
- stochastic transforms accept an optional `torch.Generator` for reproducibility.

### 8.2 Available transforms

| Type | Transform | Train default |
|---|---|---|
| Geometric | Horizontal flip | p=0.5 |
| Geometric | Vertical flip | p=0.5 |
| Geometric | Random rotate 90 | p=0.5 |
| Photometric | Brightness | configurable |
| Photometric | Contrast | configurable |
| Photometric | Gamma | configurable |
| Photometric | Noise | configurable |
| Deterministic | Pad | optional |

### 8.3 Split policy

- `train`: stochastic augmentation allowed.
- `val`: no stochastic augmentation.
- `test`: no stochastic augmentation.

The reported D9.1 run used `no_aug` for all splits.

### 8.4 Reproducibility

For the training split, the dataset creates a local generator with seed

```text
augmentation_seed + index * 1_000_003
```

This keeps augmentation reproducible per sample without mutating global RNG
state.

### 8.5 Evidence status

The augmentation module is implemented and unit-tested. It was **not** used in
the reported final run. The D13.3 augmentation experiment documents intended
configurations but its comparison artifact contains expected values and states
that the experiment was not launched. No augmentation ablation result is
claimed.

---

## 9. DataLoader and sampling

### 9.1 Split-aware loading

`src/data/dataloader.py` builds DataLoaders over the frozen split CSV files
without regenerating or reshuffling splits.

| Split | Shuffle | Augmentation | Purpose |
|---|---|---|---|
| Train | Yes, seeded generator | Optional | Optimisation |
| Validation | No | No | Model selection |
| Test | No | No | Final evaluation |

### 9.2 Sampling strategies

The DataLoader supports:

- **Uniform:** every sample equally likely.
- **Bar-presence weighted:** samples containing bar pixels are up-weighted.
- **Weighted:** per-class presence weights combined into a sample weight.

The sampler is `WeightedRandomSampler` without replacement: every training
sample is selected once per epoch, in a weight-biased order.

### 9.3 D13.5d screening result

A one-epoch GPU comparison produced:

| Strategy | Best val macro Dice |
|---|---:|
| Uniform | 0.4216686851000393 |
| Bar-presence | 0.25940663654623963 |
| Weighted | 0.3225499687984989 |

These are short screening runs, not final results. Uniform sampling performed
best in this single-epoch setting.

### 9.4 Class-weight provenance

Class weights are computed only from training-split pixel counts:

```text
counts: [17293, 3654361, 11275263, 17895]
effective_pixels: 14964812
weights: [1.0348117735499913, 0.25, 0.25, 1.0]
```

The rule is inverse frequency with median normalisation and clipping to
`[0.25, 4.0]`. Bar and arms both clip to 0.25. Validation and test counts are
never used to compute weights.

---

## 10. Data quality findings

### 10.1 Strengths

- 2,879 matched image/mask pairs with integrity checks passing.
- Mask labels are within the declared value set.
- No non-finite mask pixels.
- Deterministic, reproducible split artifacts.
- Explicit handling of 29 unmatched audit records.
- No dataset-wide preprocessing statistics, so no leakage through
  normalisation.

### 10.2 Weaknesses

- Severe pixel imbalance, especially core and star.
- Band identity is not header-verified.
- The test set is small (432 samples).
- Only one split and one seed were evaluated.
- No external validation dataset.
- No patch extraction; each galaxy is one 208x208 sample.
- The dataset is benchmark-specific and may not represent all galaxy
  morphologies.

---

## 11. Data contract summary

| Contract | Value |
|---|---|
| Image channels | 5 |
| Image dtype | `float32` |
| Image shape | `[5, 208, 208]` |
| Mask dtype | `int64` |
| Mask shape | `[208, 208]` |
| Mask values | `{0, 1, 2, 3, 255}` |
| Valid mask dtype | `bool` |
| Valid mask shape | `[208, 208]` |
| Batch image shape | `[B, 5, 208, 208]` |
| Batch mask shape | `[B, 208, 208]` |
| Ignore index | 255 |
| Number of classes | 4 |
| Normalisation | Per-band 0.5/99.5 percentile |
| Invalid fill | 0.0 |
| Spatial policy | Native, no resize |
| Split seed | 42 |
| Split sizes | 2015 / 432 / 432 |

---

## 12. What a reader should remember

1. The data pipeline is carefully audited and deterministic.
2. The four classes are core, bar, arms, and star; raw 0 is ignore.
3. The split is stratified by class presence, not pixel count.
4. E0 percentile normalisation is the only preprocessing used in the reported
   run.
5. The band order is documented but not header-verified.
6. Core and star have very low pixel support, so their metrics are noisy.
7. The preprocessing research question is not yet answered experimentally.
