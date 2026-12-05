# 09 — Complete Technical Reference

This document is the lookup reference for the repository. It consolidates the
environment, file map, configuration values, data contracts, model shapes,
experiment artifacts, commands, and glossary used throughout the report.

---

## 1. Environment

### 1.1 Documentation environment

The environment used to inspect and document the repository reports:

| Component | Version / value |
|---|---|
| OS | Windows 11 |
| Python | 3.13.3 |
| PyTorch | 2.6.0+cu126 |
| CUDA available | True |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU memory | 4096 MB |
| Compute capability | (8, 6) |
| torchvision | 0.21.0+cpu |
| transformers | 5.24.1 |
| astropy | 8.0.3 |

### 1.2 Historical experiment environment

D9.1 and D10 artifacts record:

| Component | Value |
|---|---|
| Platform | Windows-11-10.0.26300-SP0 |
| Python | 3.12.10 |
| PyTorch | 2.14.1+cu126 |
| CUDA build | 12.6 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU memory | 4.0 GB |

The `torch 2.14.1` value is unusual and may be a typo or custom build label. It
is historical metadata, not a verified package release. When reproducing, use a
current compatible PyTorch with CUDA support and record the exact version.

### 1.3 Dependency notes

- `torchvision` is CPU-only in the documentation environment but is not used by
  the SegFormer path.
- `transformers` is required to load `nvidia/mit-b0`.
- `astropy` is required for FITS I/O.
- `opencv` is required only for E3 CLAHE; the code raises an explicit error if
  it is missing.
- `matplotlib` is required for visualisation.
- FastAPI, Uvicorn, and Pydantic are required for the backend.
- Node.js and npm are required for the frontend.

---

## 2. Quick commands

All commands assume the repository root as the working directory.

### 2.1 Run the test suite

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

D11 reports 450 tests passing with 2 skipped. Test counts may change if new tests
are added.

### 2.2 Run a single test module

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_model_forward -v
```

### 2.3 Run inference on a FITS file

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe -m src.inference.predict `
  --input "path/to/new_galaxy.fits" `
  --checkpoint "experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt" `
  --output-dir "outputs/inference" `
  --device auto
```

### 2.4 Start the backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```

The API documentation is then available at `http://localhost:8000/docs`.

### 2.5 Start the frontend

```powershell
cd frontend
npm install
npm run dev
```

The Vite dev server proxies or calls the backend depending on configuration.
The production build is under `frontend/dist/`.

### 2.6 Do not run

- Do not run a new test-set evaluation without an explicit protocol.
- Do not resume the incomplete `final_b0_20261202` run and call it final.
- Do not treat D13.3/D13.4 JSON values as results.

---

## 3. Repository tree

```text
galaxy-segmentation/
  README.md
  requirements.txt
  .gitignore
  configs/
    training.yaml
    preprocessing.yaml
    model.yaml
    loss.yaml
    metrics.yaml
    dataset.yaml
    augmentation.yaml
  dataset/
    metadata/
      manifest.csv
      train.csv
      val.csv
      test.csv
      split_summary.json
      audit_summary.json
      mask_audit.json
      class_mapping.json
  src/
    data/
      fits_loader.py
      mask_decoder.py
      dataset_index.py
      dataset_audit.py
      split_dataset.py
      segmentation_dataset.py
      dataloader.py
    preprocessing/
      pipeline.py
      normalization.py
      augmentation.py
    models/
      segformer.py
      input_adapter.py
    training/
      losses.py
      engine.py
      checkpoint.py
      reproducibility.py
      train.py
    evaluation/
      metrics.py
      evaluate.py
    inference/
      predict.py
      api.py
    visualization/
      galaxy_viz.py
    classical_cv/
      ...
  experiments/
    segformer/
      d8_pilot_5ch_adapter_20260523/
      d9_expA_weighted_ce_20260524/
      d9_expA_confirmation_20261124/
      d10_final_evaluation_20261124/
      d11_visualization_inference_20261126/
      d12_comparative_analysis_20261126/
      d12_5_galaxy_lab_20261126/
      d12_6_visualization_debugging_20261127/
      d13_5d_sampling/
      d13_optimization_20261127/
      final_b0_20261202/
  backend/
    app/
      main.py
      config.py
      schemas.py
      routes/
        health.py
        analysis.py
      services/
        file_validation.py
        inference_service.py
      storage/
        analyses/
  frontend/
    src/
      App.tsx
      main.tsx
      pages/
        Overview.tsx
        NewAnalysis.tsx
        ResultsExplorer.tsx
        ModelInformation.tsx
        About.tsx
      services/api.ts
      types/index.ts
      utils/constants.ts
    package.json
    vite.config.ts
  tests/
    ... 30 modules ...
  docs/
    ... design and analysis documents ...
    final_project_technical_report/
      ... this report ...
```

---

## 4. Module reference

### 4.1 `src/data/fits_loader.py`

| Function | Purpose |
|---|---|
| `load_image_fits(fits_path, band_indices=None, sample_id=None)` | Load 5-band image, return image, valid_mask, shapes, band names |
| `load_mask_fits(mask_path, sample_id=None)` | Load integer mask and decode to training IDs |

Key constants:

```python
IMAGE_BAND_COUNT = 5
IMAGE_BAND_NAMES = ("g", "r", "i", "z", "y")
BAND_ORDER_IS_HEADER_VERIFIED = False
```

Validation:

- exactly five HDUs,
- 2D floating-point data,
- consistent shapes,
- non-empty arrays,
- selected indices unique and in `0..4`.

Returned image is raw float32. Non-finite values are preserved. The valid mask
is `True` only where all selected bands are finite.

### 4.2 `src/data/mask_decoder.py`

```python
RAW_TO_TRAINING_ID = {0: 255, 1: 0, 2: 1, 3: 2, 4: 3}
IGNORE_INDEX = 255
NUM_CLASSES = 4
TRAINING_ID_TO_CLASS_NAME = {
    0: "Galaxy center or core",
    1: "Galaxy bar",
    2: "Galaxy arms",
    3: "Star",
}
```

### 4.3 `src/data/dataset_index.py`

Builds and validates the manifest. Responsibilities:

- scan image and mask files,
- pair by sample ID,
- validate paths, shapes, dtypes,
- write `manifest.csv`,
- reject duplicates and invalid pairings.

### 4.4 `src/data/dataset_audit.py`

Builds a deterministic audit summary:

- header facts,
- manifest facts,
- reused mask-audit facts,
- no timestamps or machine-specific paths.

### 4.5 `src/data/split_dataset.py`

Implements class-presence signature stratification:

- signatures are sorted sets of raw trainable values,
- groups are processed smallest-first,
- largest-remainder apportionment,
- deterministic SHA-256 ordering,
- exact split sizes,
- seed 42.

### 4.6 `src/data/segmentation_dataset.py`

`GalaxySegmentationDataset`:

- loads image and mask,
- checks shapes against split rows,
- applies preprocessing,
- applies training-only augmentation,
- returns a typed dictionary.

`collate_galaxy_batch` stacks tensors and keeps sample IDs as a list.

### 4.7 `src/data/dataloader.py`

`build_dataloader` / `build_dataloaders`:

- split-aware,
- deterministic validation/test order,
- seeded training shuffle,
- uniform, bar-presence, weighted sampling,
- training-only class weights.

### 4.8 `src/preprocessing/normalization.py`

Per-band percentile normalisation:

```text
lo = percentile(valid, 0.5)
hi = percentile(valid, 99.5)
y = (clip(x, lo, hi) - lo) / (hi - lo)
```

Degenerate band maps to zeros. Non-finite values are ignored in percentile
estimation and handled by the pipeline fill.

### 4.9 `src/preprocessing/pipeline.py`

`PreprocessingConfig`:

```python
operation_order = ("background", "asinh", "normalize", "contrast")
invalid_fill = 0.0
```

Supports dict/JSON serialization and a digest. `preprocess_image` applies the
configured operations and fills invalid pixels. `preprocess_sample` handles
image and mask together.

### 4.10 `src/preprocessing/augmentation.py`

Synchronized transforms:

- geometric: hflip, vflip, rot90,
- photometric: brightness, contrast, gamma, noise,
- deterministic pad.

Geometric transforms update image, mask, and valid mask. Photometric transforms
update only the image.

### 4.11 `src/models/input_adapter.py`

`FiveToThreeConvAdapter`:

```python
nn.Conv2d(5, 3, kernel_size=1, bias=True)
```

Kaiming-uniform weight init, uniform bias init. `build_input_adapter` factory.

### 4.12 `src/models/segformer.py`

`SegFormerForSegmentation`:

- loads `SegformerModel` from `nvidia/mit-b0`,
- reads `hidden_sizes`,
- builds per-stage `nn.Linear`,
- resizes to stage-1 grid,
- concatenates,
- fuses with Conv2d + BatchNorm2d + GELU + Dropout2d,
- predicts 4 logits,
- upsamples to input size,
- returns raw logits.

`build_segformer(config, **kwargs)` factory.

### 4.13 `src/training/losses.py`

| Function | Purpose |
|---|---|
| `ignore_aware_cross_entropy` | Weighted CE with ignore index |
| `dice_loss` | Per-class Dice loss |
| `focal_loss` | Focal loss |
| `tversky_loss` | Tversky loss |
| `combined_segmentation_loss` | Weighted combination |
| `build_loss` | Factory from config |
| `compute_class_weights_from_counts` | Inverse-frequency weights with median clip |
| `effective_valid_mask` | `valid_mask & (target != ignore_index)` |

### 4.14 `src/training/engine.py`

`TrainingEngine`:

- validates config,
- builds model/loss/optimizer/scheduler,
- runs epochs,
- accumulates metrics,
- saves best checkpoint,
- writes history and summary,
- records hardware and git metadata.

### 4.15 `src/training/checkpoint.py`

`save_checkpoint` / `load_checkpoint`:

Required keys:

```python
{"model_state", "optimizer_state", "scheduler_state",
 "epoch", "best_val_macro_dice", "config", "metadata"}
```

### 4.16 `src/training/reproducibility.py`

`seed_everything(seed)` for deterministic seeding.

### 4.17 `src/evaluation/metrics.py`

`SegmentationMetrics`:

- count-based confusion matrix,
- ignore-aware effective pixels,
- per-class Dice, IoU, precision, recall, F1,
- macro averages,
- pixel accuracy,
- absent-class policy `exclude` or `zero`.

### 4.18 `src/inference/predict.py`

- `load_inference_model`,
- `predict_fits`,
- CLI `main`.

Outputs per sample:

```text
original_display.png
predicted_mask.png
overlay.png
four_panel.png
prediction.npy
class_probabilities.npy
metadata.json
```

### 4.19 `src/visualization/galaxy_viz.py`

- `make_display_image`,
- `colorize_mask`,
- `overlay_prediction`,
- `save_class_legend`,
- `plot_four_panel`.

Fixed palette:

```text
core:   (229, 57, 53)
bar:    (251, 140, 0)
arms:   (0, 188, 212)
star:   (253, 216, 53)
ignore: (26, 26, 26)
```

### 4.20 Empty or placeholder modules

| File | Lines | Status |
|---|---:|---|
| `src/evaluation/evaluate.py` | 0 | Empty |
| `src/inference/api.py` | 0 | Empty |
| `src/training/train.py` | 21 | Raises `RuntimeError` by design |

---

## 5. Configuration reference

### 5.1 `configs/training.yaml`

| Key | Value |
|---|---|
| `seed` | 42 |
| `augmentation` | `no_aug` |
| `sampling.strategy` | `uniform` |
| `sampling.strength` | 1.0 |
| `sampling.seed` | 42 |
| `sampling.per_class_weights` | null |
| `epochs` | 2 (D8 pilot config) |
| `batch_size` | 2 |
| `eval_batch_size` | 2 |
| `lr` | 6.0e-5 |
| `weight_decay` | 0.01 |
| `grad_clip_norm` | 1.0 |
| `amp` | false |
| `patience` | 2 |
| `min_delta` | 0.0 |
| `log_interval` | 5 |
| `device` | auto |
| `checkpoint_dir` | `experiments/segformer/d8_pilot_5ch_adapter_20260523/checkpoints` |
| `model.name` | `segformer_b0` |
| `model.encoder_checkpoint` | `nvidia/mit-b0` |
| `model.input_strategy` | `five_channel_adapter` |

Note: the checked-in `training.yaml` describes the D8 pilot. The D9.1 run used
5 epochs. Always read the experiment metadata for the actual run.

### 5.2 `configs/preprocessing.yaml`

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

### 5.3 `configs/model.yaml`

| Key | Value |
|---|---|
| `encoder.checkpoint` | `nvidia/mit-b0` |
| `encoder.pretrained` | true |
| `encoder.encoder_trainable` | true |
| `input.channels` | 3 (pretrained stem value) |
| `input.height` | 256 (template value) |
| `input.width` | 256 (template value) |
| `decoder.embed_dim` | 256 |
| `decoder.dropout` | 0.1 |
| `head.num_classes` | 4 |
| `head.ignore_index` | 255 |

The input height/width in `model.yaml` are template values. The actual dataset
policy in `dataset.yaml` is native 208x208 with no resize.

### 5.4 `configs/loss.yaml`

| Key | Value |
|---|---|
| `num_classes` | 4 |
| `ignore_index` | 255 |
| `cross_entropy.enabled` | true |
| `cross_entropy.weight` | 1.0 |
| `cross_entropy.class_weights` | null (deferred) |
| `dice.enabled` | true |
| `dice.weight` | 1.0 |
| `dice.smooth` | 1.0e-6 |
| `dice.present_only` | true |
| `combined.all_invalid_loss` | `error` |

The D9.1 run supplied class weights explicitly; the YAML default is null.

### 5.5 `configs/metrics.yaml`

Metrics:

```text
per_class_dice, macro_dice,
per_class_iou, macro_iou,
per_class_precision, per_class_recall, per_class_f1,
macro_f1, pixel_accuracy
```

Aggregation: `count_based_confusion_matrix`, batch averaging forbidden.  
Absent-class policy: `exclude`.

### 5.6 `configs/dataset.yaml`

| Key | Value |
|---|---|
| `splits.directory` | `dataset/metadata` |
| `splits.regenerate` | false |
| `loader.band_indices` | null |
| `loader.documented_band_order` | `[g, r, i, z, y]` |
| `loader.band_order_header_verified` | false |
| `preprocessing.config_source` | `configs/preprocessing.yaml` |
| `spatial.policy` | native |
| `spatial.original_size` | `[208, 208]` |
| `spatial.prepared_size` | `[208, 208]` |
| `spatial.resize` | false |
| `spatial.pad_to` | null |
| `dataloader.batch_size` | 2 |
| `dataloader.eval_batch_size` | 2 |
| `dataloader.num_workers` | 0 |
| `dataloader.pin_memory` | false |
| `dataloader.drop_last` | false |
| `dataloader.shuffle_train` | true |
| `dataloader.shuffle_val` | false |
| `dataloader.shuffle_test` | false |
| `dataloader.seed` | 42 |
| `model_input.selected_strategy` | `five_channel_adapter` |
| `model_input.decision_status` | `resolved_for_d8_pilot_option_b` |

### 5.7 `configs/augmentation.yaml`

| Split | Stochastic augmentation |
|---|---|
| train | allowed |
| val | forbidden |
| test | forbidden |

Train defaults include hflip, vflip, rot90, and photometric jitter.

---

## 6. Data artifacts

### 6.1 `dataset/metadata/split_summary.json`

| Field | Value |
|---|---|
| Manifest samples | 2,879 |
| Train | 2,015 |
| Validation | 432 |
| Test | 432 |
| Seed | 42 |
| Ratios | 0.7 / 0.15 / 0.15 |
| Stratification | Class-presence signature |
| Integrity | All pass |
| Mask audit records | 2,908 |
| Matched audit records | 2,879 |
| Unmatched audit IDs | 29 |

### 6.2 `dataset/metadata/class_mapping.json`

```json
{
  "num_trainable_classes": 4,
  "ignore_index": 255,
  "raw_to_training_id": {"0": 255, "1": 0, "2": 1, "3": 2, "4": 3},
  "training_id_to_class_name": {
    "0": "Galaxy center or core",
    "1": "Galaxy bar",
    "2": "Galaxy arms",
    "3": "Star"
  }
}
```

### 6.3 Split pixel totals

| Split | Core | Bar | Arms | Star | Effective |
|---|---:|---:|---:|---:|---:|
| Train | 17,293 | 3,654,361 | 11,275,263 | 17,895 | 14,964,812 |
| Validation | 3,603 | 812,660 | 2,577,979 | 3,410 | 3,397,652 |
| Test | 3,679 | 706,693 | 2,569,669 | 3,646 | 3,283,687 |

### 6.4 `dataset/metadata/audit_summary.json`

Raw mask value frequencies across 2,908 mask records:

| Raw value | Masks | Pixels |
|---:|---:|---:|
| 0 | 2,907 | 103,962,425 |
| 1 | 2,902 | 24,812 |
| 2 | 2,520 | 5,242,726 |
| 3 | 2,638 | 16,556,365 |
| 4 | 1,866 | 25,384 |

No non-finite mask pixels. No non-integer-like mask HDUs.

---

## 7. Model specification

### 7.1 Input

```text
[B, 5, 208, 208] float32
```

### 7.2 Adapter

```text
Conv2d(5, 3, kernel_size=1, bias=True)
```

Output `[B, 3, 208, 208]`.

### 7.3 Encoder

```text
SegformerModel.from_pretrained("nvidia/mit-b0")
hidden_sizes = [32, 64, 160, 256]
```

Outputs four stage feature maps.

### 7.4 Decoder

```text
Linear(32, 256)
Linear(64, 256)
Linear(160, 256)
Linear(256, 256)
bilinear resize to stage-1 grid
concat -> [B, 1024, 52, 52]
Conv2d(1024, 256, 1, bias=False)
BatchNorm2d(256)
GELU
Dropout2d(0.1)
Conv2d(256, 4, 1)
bilinear upsample to [B, 4, 208, 208]
```

### 7.5 Parameter counts (derived)

| Component | Parameters |
|---|---:|
| Adapter | 18 |
| Projections | 132,096 |
| Fusion conv | 262,144 |
| Fusion BatchNorm | 512 |
| Head | 1,028 |
| **Total adapter + decoder** | **395,798** |

Encoder total not measured in this audit.

---

## 8. Training specification

### 8.1 D9.1

| Item | Value |
|---|---|
| Seed | 42 |
| Epochs | 5 |
| Batch size | 2 |
| Optimizer | AdamW |
| LR | 6e-5 |
| Weight decay | 0.01 |
| Grad clip | 1.0 |
| AMP | false |
| Scheduler | ReduceLROnPlateau(max, 0.5, 2, 1e-7) |
| Loss | CE + Dice |
| Class weights | `[1.0348117735499913, 0.25, 0.25, 1.0]` |
| Sampling | Uniform |
| Augmentation | `no_aug` |
| Selection | Val macro Dice |
| Test accessed | No |
| Peak GPU memory | 183.25 MB |

### 8.2 Validation history

```text
epoch 1: 0.37815
epoch 2: 0.34852
epoch 3: 0.48420
epoch 4: 0.56991
epoch 5: 0.58722
```

### 8.3 Checkpoint

```text
experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt
```

---

## 9. Metrics specification

For class `c`:

```text
Dice_c      = 2 TP_c / (2 TP_c + FP_c + FN_c)
IoU_c       = TP_c / (TP_c + FP_c + FN_c)
Precision_c = TP_c / (TP_c + FP_c)
Recall_c    = TP_c / (TP_c + FN_c)
F1_c        = 2 Precision_c Recall_c / (Precision_c + Recall_c)
```

Macro:

```text
MacroDice = mean over classes present in ground truth
```

Pixel accuracy:

```text
sum_c TP_c / effective_pixels
```

Effective pixels:

```text
valid_mask AND target != 255
```

Aggregation:

```text
global confusion matrix, counts summed over batches
```

---

## 10. Experiment artifact map

| Run | Directory | Key files |
|---|---|---|
| D8 | `d8_pilot_5ch_adapter_20260523/` | `pilot_summary.json` |
| D9A | `d9_expA_weighted_ce_20260524/` | summary, metadata |
| D9.1 | `d9_expA_confirmation_20261124/full/` | `summary.json`, `experiment_meta.json`, `checkpoints/best.pt` |
| D10 | `d10_final_evaluation_20261124/` | `test_metrics.json`, `run_d10_evaluation.py` |
| D11 | `d11_visualization_inference_20261126/` | `D11_REPORT.md`, `error_analysis_table.json`, visualisations, inference demo |
| D12 | `d12_comparative_analysis_20261126/` | `D12_REPORT.md`, `official_test_results.json`, figures |
| D12.5 | `d12_5_galaxy_lab_20261126/` | app architecture, API docs, test report |
| D12.6 | `d12_6_visualization_debugging_20261127/` | debugging and verification reports |
| D13.5d | `d13_5d_sampling/` | `stage_summary.json`, per-strategy summaries, `gpu_preflight.json` |
| D13.3/D13.4 | `d13_optimization_20261127/` | planning and hypothetical comparisons |
| Final B0 | `final_b0_20261202/` | config, 3-epoch history, no summary |

### 10.1 D10 authoritative metrics

```text
macro_dice: 0.6063342833945118
macro_iou: 0.462152333316027
pixel_accuracy: 0.8313472020932567
macro_precision: 0.6428329697869394
macro_recall: 0.6649123096031851
n_samples: 432
effective_pixels: 3283687
checkpoint_epoch: 5
tuning_performed: false
```

Per-class:

| Class | Dice | IoU | Precision | Recall | Support |
|---|---:|---:|---:|---:|---:|
| Core | 0.5126782884310618 | 0.34469898774640384 | 0.49858720780888777 | 0.5275890187550965 | 3,679 |
| Bar | 0.4316489084178542 | 0.27522466795518896 | 0.799719769997014 | 0.29559936209924254 | 706,693 |
| Arms | 0.901584542845906 | 0.8208046754748325 | 0.835454912540064 | 0.9790829091217584 | 2,569,669 |
| Star | 0.5794253938832252 | 0.4078810020876827 | 0.4375699888017917 | 0.857377948436643 | 3,646 |

Confusion matrix:

```text
[[1941, 1714, 16, 8],
 [1815, 208898, 495055, 925],
 [137, 50528, 2515919, 3085],
 [0, 74, 446, 3126]]
```

### 10.2 D9.1 summary

```text
best_val_macro_dice: 0.5872183223848647
best_epoch: 5
epochs_ran: 5
test_split_accessed: false
```

### 10.3 D8 summary

```text
best_val_macro_dice: 0.3908609148608032
best_epoch: 2
epochs_ran: 2
```

### 10.4 D13.5d sampling

```text
uniform:      0.4216686851000393
bar_presence: 0.25940663654623963
weighted:     0.3225499687984989
```

### 10.5 Incomplete final run

```text
epoch 1: 0.382337628035817
epoch 2: 0.35864017916154634
epoch 3: 0.47172568326228453
```

No `summary.json`. Not final.

---

## 11. Backend API reference

Base URL: `http://localhost:8000`

| Method | Path | Body / params | Response |
|---|---|---|---|
| GET | `/` | — | App name, version, docs link |
| GET | `/api/health` | — | Status, checkpoint availability, devices |
| GET | `/api/model-info` | — | Architecture, checkpoint, D10 reference metrics |
| POST | `/api/analysis/validate` | multipart file | Validation result |
| POST | `/api/analysis` | multipart file, `device` | Analysis result |
| GET | `/api/analysis/{id}` | — | Stored result or error |
| GET | `/api/analysis/{id}/status` | — | Status and stage |
| GET | `/api/analysis/{id}/files/{filename}` | — | File download |

### 11.1 Upload limits

- `MAX_UPLOAD_BYTES` enforced during streaming upload.
- Files larger than the limit return HTTP 413.
- Analysis IDs must be alphanumeric.
- Download filenames must be in `ALLOWED_DOWNLOADS`.
- Paths are checked to prevent traversal.

### 11.2 Model info

`/api/model-info` returns:

- architecture,
- backbone,
- input channels,
- output classes,
- class names,
- checkpoint path,
- input resolution,
- adapter type,
- checkpoint epoch,
- best validation macro Dice,
- D10 reference metrics.

Note: the per-class D10 values in the backend differ slightly from
`test_metrics.json` in the seventh decimal. Use the JSON as authoritative.

---

## 12. Frontend reference

| File | Purpose |
|---|---|
| `src/App.tsx` | Application shell and routing |
| `src/main.tsx` | React entry point |
| `src/pages/Overview.tsx` | Overview page |
| `src/pages/NewAnalysis.tsx` | Upload and analysis |
| `src/pages/ResultsExplorer.tsx` | Result browsing |
| `src/pages/ModelInformation.tsx` | Model and D10 metrics |
| `src/pages/About.tsx` | Project context |
| `src/services/api.ts` | Backend API client |
| `src/types/index.ts` | TypeScript types |
| `src/utils/constants.ts` | Shared constants |
| `src/styles/index.css` | Tailwind styles |

The frontend is a demonstration interface, not a validated clinical or
scientific tool.

---

## 13. Testing reference

### 13.1 Test modules by area

| Area | Modules |
|---|---|
| Data loading | `test_fits_loader`, `test_mask_decoder`, `test_dataset_contract`, `test_data_model_contract` |
| Manifest and audit | `test_dataset_index`, `test_dataset_audit` |
| Splits | `test_dataset_split` |
| Dataset and loader | `test_galaxy_dataset`, `test_galaxy_dataloader`, `test_alignment` |
| Preprocessing | `test_preprocessing`, `test_preprocessing_pipeline` |
| Augmentation | `test_augmentation` |
| Model | `test_model_forward`, `test_integration` |
| Losses | `test_losses` |
| Training | `test_training_engine`, `test_d9_weighted_experiment` |
| Metrics | `test_metrics`, `test_evaluation_semantics` |
| Inference and visualisation | `test_d11_inference_visualization` |
| Classical CV | `test_baseline`, `test_band_comparison`, `test_connected_components`, `test_enhancement`, `test_morphology`, `test_patches`, `test_patch_dataset`, `test_thresholding`, `test_watershed` |

### 13.2 Reported full-suite result

```text
Ran 450 tests in 30.314s - OK (skipped=2), EXIT=0
```

This result is from D11. Re-run the suite after any change.

---

## 14. Troubleshooting

### 14.1 `transformers` cannot load `nvidia/mit-b0`

- Check network access or set `HF_HUB_OFFLINE=1` if the model is cached.
- Verify `transformers` is installed in the active environment.
- Verify the checkpoint id is exactly `nvidia/mit-b0`.

### 14.2 CUDA out of memory

- Reduce batch size.
- Keep AMP disabled only if memory allows; otherwise consider AMP in a future
  controlled run.
- Ensure no other process is using the GPU.
- The reported run used only 183 MB, so OOM is unlikely with batch size 2.

### 14.3 FITS load error

- Verify the file has exactly five image HDUs.
- Verify each HDU is 2D and floating-point.
- Verify all bands have the same shape.
- Check that the mask has the same spatial shape as the image.

### 14.4 CLAHE error

- E3 requires OpenCV. Either install OpenCV or use E0/E1/E2/E4 without contrast.

### 14.5 Shape mismatch in the dataset

- The split CSV records a shape that differs from the loaded FITS.
- Check that the correct image/mask pair is referenced.
- Do not resize silently; fix the data or the split record.

### 14.6 Empty evaluation module

- `src/evaluation/evaluate.py` is empty by design in the current repository.
- Use the D10 experiment script or `src/evaluation/metrics.py` directly.

### 14.7 Backend cannot find the checkpoint

- Check `DEFAULT_CHECKPOINT` in `backend/app/config.py`.
- Verify the D9.1 `best.pt` exists at the expected path.
- Check `/api/health` for `checkpoint_available`.

### 14.8 Frontend cannot reach the backend

- Verify the backend is running on the expected port.
- Check CORS origins in `backend/app/config.py`.
- Check the Vite proxy or API base URL.

---

## 15. Glossary

| Term | Meaning |
|---|---|
| **Adapter** | Learned 1x1 convolution mapping 5 bands to 3 channels |
| **AMP** | Automatic mixed precision |
| **Class-presence signature** | Sorted set of raw trainable mask values present in a sample |
| **Confusion matrix** | Table of ground-truth vs predicted class counts |
| **Dice** | Overlap metric, `2TP / (2TP + FP + FN)` |
| **E0-E4** | Preprocessing profiles |
| **Effective pixels** | Valid pixels that are not ignore |
| **FITS** | Flexible Image Transport System, astronomy file format |
| **HDU** | Header/Data Unit in a FITS file |
| **Ignore index** | Label 255, excluded from loss and metrics |
| **IoU** | Intersection over Union |
| **Macro average** | Unweighted mean over classes |
| **MiT-B0** | Smallest hierarchical transformer encoder in SegFormer |
| **Percentile normalisation** | Clip to percentiles, then min-max scale |
| **SegFormer** | Hierarchical transformer segmentation architecture |
| **Transfer learning** | Initialise from a pretrained model and fine-tune |
| **Valid mask** | Boolean mask, true where all selected bands are finite |

---

## 16. Verification checklist

Use this checklist before presenting or submitting.

- [ ] State the final run as D9.1, not D8, D9A, D13.3, D13.4, or
      `final_b0_20261202`.
- [ ] Quote validation macro Dice as 0.5872183223848647.
- [ ] Quote test macro Dice as 0.6063342833945118.
- [ ] Quote test macro IoU as 0.462152333316027.
- [ ] Quote test pixel accuracy as 0.8313472020932567.
- [ ] Quote bar recall as 0.29559936209924254.
- [ ] Quote bar-to-arms errors as 495,055.
- [ ] State that only E0 preprocessing was used in the reported run.
- [ ] State that the preprocessing research question remains open.
- [ ] State that the decoder is custom, not official SegFormer.
- [ ] State that band order is not header-verified.
- [ ] State that the model is not converged (5 epochs).
- [ ] State that the evaluation is single-seed and single-split.
- [ ] Do not present D13.3/D13.4 values as results.
- [ ] Do not present the incomplete final run as final.
- [ ] Do not claim architecture superiority without a controlled comparison.
- [ ] Do not claim production readiness.

---

## 17. Evidence index

| Claim | Evidence |
|---|---|
| 2,879 samples | `dataset/metadata/split_summary.json` |
| 2015 / 432 / 432 split | split CSV files, `split_summary.json` |
| Label mapping | `dataset/metadata/class_mapping.json`, `src/data/mask_decoder.py` |
| Band order not verified | `BAND_ORDER_IS_HEADER_VERIFIED = False` |
| Native 208x208 | `configs/dataset.yaml`, split summary |
| E0 preprocessing | `configs/preprocessing.yaml`, `src/preprocessing/pipeline.py` |
| 5-to-3 adapter | `src/models/input_adapter.py` |
| Encoder hidden sizes | `src/models/segformer.py`, loaded config |
| Custom decoder | `src/models/segformer.py` |
| CE+Dice loss | `src/training/losses.py`, D9.1 metadata |
| D9.1 hyperparameters | `d9_expA_confirmation_20261124/full/experiment_meta.json` |
| D9.1 validation progression | `.../full/summary.json` |
| D10 official metrics | `d10_final_evaluation_20261124/test_metrics.json` |
| D11 error analysis | `d11_visualization_inference_20261126/error_analysis_table.json` |
| D12 comparison | `d12_comparative_analysis_20261126/D12_REPORT.md` |
| D13.5d sampling | `d13_5d_sampling/stage_summary.json` |
| D13.3/D13.4 hypothetical | `d13_optimization_20261127/` reports |
| Incomplete final run | `final_b0_20261202/checkpoints/history.jsonl` |
| Empty evaluate module | `src/evaluation/evaluate.py` (0 lines) |
| Empty inference api | `src/inference/api.py` (0 lines) |
| Training placeholder | `src/training/train.py` |
| Backend endpoints | `backend/app/routes/` |
| Frontend pages | `frontend/src/pages/` |
| Test suite | `tests/`, D11 report |
