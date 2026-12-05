# 07 — Engineering Contributions

This document describes the software engineering delivered by the project:
modular data handling, reproducible experiments, evaluation tooling, inference,
visualisation, a FastAPI backend, and a React frontend. It also records the
engineering gaps that remain.

---

## 1. Engineering philosophy

The repository is organised around four principles:

1. **Determinism.** Splits, preprocessing, seeds, and artifact generation are
   designed to be reproducible.
2. **Explicit contracts.** Data shapes, dtypes, label mappings, and config
   schemas are validated at boundaries.
3. **Evidence separation.** Audit summaries distinguish re-derived facts from
   reused artifacts; experiment reports distinguish observations from
   hypotheses.
4. **No silent failure.** Invalid FITS files, shape mismatches, missing OpenCV,
   and bad configs raise explicit errors.

These principles are visible in the code structure and in the test suite.

---

## 2. Repository structure

```text
src/
  data/
    fits_loader.py          FITS image and mask loading
    mask_decoder.py         raw-to-training label mapping
    dataset_index.py        manifest construction and validation
    dataset_audit.py        deterministic audit summaries
    split_dataset.py        class-presence stratified splits
    segmentation_dataset.py PyTorch Dataset and collate
    dataloader.py           split-aware DataLoader and samplers
  preprocessing/
    pipeline.py             E0-E4 composition and invalid fill
    normalization.py        percentile normalisation
    augmentation.py         synchronized image/mask transforms
  models/
    segformer.py            SegFormer-B0 with custom decoder
    input_adapter.py        5-to-3 learned adapter
  training/
    losses.py               CE, Dice, Focal, Tversky, combined
    engine.py               training/validation loop
    checkpoint.py           save/load/resume
    reproducibility.py      seed control
    train.py                intentional placeholder
  evaluation/
    metrics.py              count-based metrics
    evaluate.py             empty placeholder (0 lines)
  inference/
    predict.py              unseen-FITS prediction CLI
    api.py                  empty placeholder (0 lines)
  visualization/
    galaxy_viz.py           four-panel figures and overlays
  classical_cv/             classical baseline components
configs/                    YAML configuration files
dataset/metadata/           manifest, splits, audit, class mapping
experiments/segformer/      experiment artifacts and reports
backend/                    FastAPI application
frontend/                   React/Vite application
tests/                      30 test modules
docs/                       design, analysis, and this report
```

---

## 3. Data engineering

### 3.1 FITS loader

`src/data/fits_loader.py`:

- validates exactly five image HDUs,
- validates 2D floating-point data,
- validates consistent shapes across bands,
- supports explicit band selection by HDU index,
- preserves non-finite values,
- builds a `valid_mask` that is `True` only where all selected bands are finite,
- returns a typed dictionary with image, mask, shapes, band names, and
  non-finite counts.

The loader does not normalise. This separation keeps file I/O independent from
preprocessing policy.

### 3.2 Mask decoder

`src/data/mask_decoder.py`:

- defines the raw-to-training mapping,
- defines `IGNORE_INDEX = 255`,
- defines `NUM_CLASSES = 4`,
- defines class names used consistently across training, metrics, inference,
  visualisation, and the frontend.

A single source of truth for class names prevents label drift between modules.

### 3.3 Manifest and audit

`src/data/dataset_index.py` builds the manifest and validates pairing.  
`src/data/dataset_audit.py` produces a deterministic, machine-readable audit
that separates:

- header facts re-derived from the current dataset,
- manifest facts,
- reused pixel-level facts from `mask_audit.json`.

The audit writes no timestamps or machine-specific absolute paths, so the same
dataset produces byte-identical output. This is a strong reproducibility
feature.

### 3.4 Split engineering

`src/data/split_dataset.py` implements class-presence signature stratification
with:

- deterministic SHA-256 ordering,
- smallest-signature-first placement,
- largest-remainder apportionment,
- exact global split sizes,
- explicit handling of unmatched audit records.

The split artifacts are frozen and versioned in `dataset/metadata/`.

### 3.5 Dataset and DataLoader

`src/data/segmentation_dataset.py`:

- loads image and mask,
- verifies shapes against the split record,
- applies preprocessing,
- validates tensor types and shapes,
- applies augmentation only for training,
- returns a documented dictionary.

`src/data/dataloader.py`:

- builds split-aware loaders,
- keeps validation and test order deterministic,
- uses a seeded generator for training shuffling,
- supports uniform, bar-presence, and weighted sampling,
- computes class weights from training counts only.

---

## 4. Preprocessing engineering

`src/preprocessing/normalization.py` implements robust per-band percentile
normalisation with explicit handling of:

- non-finite pixels,
- degenerate bands,
- valid-pixel-only percentile estimation.

`src/preprocessing/pipeline.py`:

- defines a frozen `PreprocessingConfig`,
- enforces the operation order,
- supports serialization to and from dict/JSON,
- computes a digest for reproducibility,
- applies a deterministic invalid fill,
- raises an explicit error when CLAHE is requested without OpenCV.

`src/preprocessing/augmentation.py`:

- applies geometric transforms identically to image, mask, and valid mask,
- applies photometric transforms only to the image,
- accepts a `torch.Generator` for reproducibility,
- restricts stochastic augmentation to the training split.

---

## 5. Model engineering

`src/models/input_adapter.py`:

- implements a minimal 1x1 Conv2d 5-to-3 adapter,
- uses Kaiming-uniform initialisation,
- exposes a `build_input_adapter` factory,
- keeps the pretrained stem unchanged.

`src/models/segformer.py`:

- loads a genuine pretrained MiT-B0 encoder,
- reads encoder hidden sizes from config,
- builds per-stage linear projections,
- resizes and concatenates stage features,
- fuses with Conv2d + BatchNorm + GELU + Dropout2d,
- predicts four logits,
- upsamples to input resolution,
- returns raw logits,
- exposes freeze/unfreeze helpers.

The model is deliberately small in its custom components, which keeps the
trainable parameter count manageable on a 4 GB GPU.

---

## 6. Training engineering

`src/training/losses.py`:

- implements ignore-aware cross-entropy,
- implements Dice loss,
- implements focal loss,
- implements Tversky loss,
- implements combined loss,
- computes class weights from counts,
- never mutates inputs.

`src/training/engine.py`:

- validates configuration,
- builds model, loss, optimizer, and scheduler,
- runs training and validation,
- accumulates metrics,
- saves the best checkpoint,
- writes history and summary artifacts,
- records hardware and git metadata.

`src/training/checkpoint.py`:

- saves model, optimizer, scheduler, epoch, best score, config, and metadata,
- validates required keys on load,
- creates parent directories,
- avoids storing raw data.

`src/training/reproducibility.py`:

- provides `seed_everything(seed)`.

### 6.1 Intentional placeholders

- `src/training/train.py` raises `RuntimeError` by design. It is a guardrail,
  not the training entry point.
- `src/evaluation/evaluate.py` is empty (0 lines).
- `src/inference/api.py` is empty (0 lines).

These are not hidden. The report flags them so that a reader does not expect
functionality that is not there.

---

## 7. Evaluation engineering

`src/evaluation/metrics.py` implements:

- ignore-aware effective pixel selection,
- count-based global confusion matrix,
- per-class Dice, IoU, precision, recall, F1,
- macro averages,
- pixel accuracy,
- absent-class policy `exclude`,
- configurable class names and ignore index.

The metrics are computed from summed counts, not by averaging batch metrics.
This is the correct approach for imbalanced segmentation.

The official D10 evaluation is implemented by
`experiments/segformer/d10_final_evaluation_20261124/run_d10_evaluation.py`,
not by the empty `src/evaluation/evaluate.py`.

---

## 8. Inference engineering

`src/inference/predict.py` provides:

- `load_inference_model(checkpoint, device)`,
- `predict_fits(fits_path, checkpoint, output_dir, device, preloaded)`,
- a CLI `main()`.

It:

- loads a five-band FITS image,
- applies the training preprocessing contract,
- runs the adapter and model,
- computes softmax probabilities,
- takes argmax,
- marks invalid pixels as ignore,
- writes PNGs, `.npy` arrays, and `metadata.json`,
- works on CPU or CUDA,
- requires no ground-truth mask,
- performs no weight updates.

The backend wraps this function rather than reimplementing inference.

---

## 9. Visualisation engineering

`src/visualization/galaxy_viz.py` provides:

- a fixed class colour palette,
- `make_display_image()` for a display composite,
- `colorize_mask()` for class masks,
- `overlay_prediction()` for overlays,
- `save_class_legend()` for a legend,
- `plot_four_panel()` for original / ground truth / prediction / overlay.

The palette is shared with the backend and frontend, which keeps figures
consistent across the report, the API, and the UI.

The display composite uses documented positional bands `[1, 2, 3]` for
visualisation only. It is not a physical colour claim.

---

## 10. Backend engineering

The backend is a FastAPI application under `backend/app/`.

### 10.1 Structure

```text
backend/app/
  main.py                 FastAPI app and CORS
  config.py               paths, limits, checkpoint, origins
  schemas.py              response models
  routes/
    health.py             /api/health, /api/model-info
    analysis.py           upload, validate, run, status, download
  services/
    file_validation.py    FITS validation
    inference_service.py  model cache and analysis orchestration
  storage/
    analyses/             per-analysis input, outputs, result.json
```

### 10.2 Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | App name, version, docs link |
| GET | `/api/health` | Status, checkpoint availability, devices |
| GET | `/api/model-info` | Architecture, checkpoint, D10 reference metrics |
| POST | `/api/analysis/validate` | Validate an uploaded FITS file |
| POST | `/api/analysis` | Run inference and return results |
| GET | `/api/analysis/{id}` | Fetch a stored result or error |
| GET | `/api/analysis/{id}/status` | Poll analysis status |
| GET | `/api/analysis/{id}/files/{filename}` | Download an allowed output file |

### 10.3 Safety and robustness

- Upload size limit (`MAX_UPLOAD_BYTES`).
- FITS validation before inference.
- Analysis IDs restricted to alphanumeric characters.
- Path traversal checks on analysis directories and downloads.
- Allowed-download allowlist.
- Model cache guarded by a lock.
- Errors written to `error.json` and exposed through the status endpoint.
- Input copied into an isolated analysis directory.

### 10.4 Model info discrepancy

`/api/model-info` returns D10 macro metrics that match `test_metrics.json`, but
its per-class values differ from the authoritative JSON in the seventh decimal
place. For example, core Dice is `0.5126783762680193` in the backend and
`0.5126782884310618` in `test_metrics.json`.

The authoritative source is `test_metrics.json`. The backend values appear to
be a separately rounded or separately copied set. This is a minor consistency
issue worth fixing, not a scientific discrepancy.

---

## 11. Frontend engineering

The frontend is a React + TypeScript + Vite application under `frontend/src/`.

### 11.1 Pages

| Page | Purpose |
|---|---|
| `Overview.tsx` | Project and model overview |
| `NewAnalysis.tsx` | Upload a FITS file and run analysis |
| `ResultsExplorer.tsx` | Browse results and outputs |
| `ModelInformation.tsx` | Architecture and D10 reference metrics |
| `About.tsx` | Project context |

### 11.2 Services and types

- `services/api.ts` wraps the backend endpoints.
- `types/index.ts` defines response types.
- `utils/constants.ts` holds shared constants.
- Tailwind CSS provides styling.

### 11.3 Build

A production build exists under `frontend/dist/`. The report does not claim that
the frontend was formally usability-tested. It is a demonstration interface.

---

## 12. Testing

The repository contains 30 test modules:

```text
test_alignment.py
test_augmentation.py
test_band_comparison.py
test_baseline.py
test_connected_components.py
test_d11_inference_visualization.py
test_d9_weighted_experiment.py
test_dataset_audit.py
test_dataset_contract.py
test_dataset_index.py
test_dataset_split.py
test_data_model_contract.py
test_enhancement.py
test_evaluation_semantics.py
test_fits_loader.py
test_galaxy_dataloader.py
test_galaxy_dataset.py
test_integration.py
test_losses.py
test_mask_decoder.py
test_metrics.py
test_model_forward.py
test_morphology.py
test_patches.py
test_patch_dataset.py
test_preprocessing.py
test_preprocessing_pipeline.py
test_thresholding.py
test_training_engine.py
test_watershed.py
```

D11 reports the full suite as:

```text
Ran 450 tests in 30.314s - OK (skipped=2), EXIT=0
```

### 12.1 What is tested

- FITS loading and validation,
- mask decoding,
- manifest and audit determinism,
- split integrity,
- dataset contracts and alignment,
- preprocessing operations,
- augmentation synchronization,
- model forward shapes,
- loss behaviour,
- metric semantics,
- training engine mechanics,
- inference and visualisation,
- classical CV components.

### 12.2 What is not tested

- Full training convergence,
- multi-seed stability,
- external dataset generalisation,
- production load or security,
- frontend usability,
- the D13.3/D13.4 planning scripts.

Tests verify code behaviour, not scientific validity.

---

## 13. Configuration engineering

The `configs/` directory separates concerns:

| File | Controls |
|---|---|
| `training.yaml` | Seed, epochs, batch size, optimizer, scheduler, checkpoint path |
| `preprocessing.yaml` | E0-E4 profile and percentiles |
| `model.yaml` | Encoder, input, decoder, head |
| `loss.yaml` | CE, Dice, combined formula, ignore policy |
| `metrics.yaml` | Metric list, aggregation, absent-class policy |
| `dataset.yaml` | Splits, loader, preprocessing, spatial policy, channel decision |
| `augmentation.yaml` | Train/val/test transform policies |

The configuration is explicit and serializable. Experiment metadata records the
resolved config, which makes runs auditable.

---

## 14. Reproducibility engineering

The project records:

- git branch and HEAD,
- platform and Python version,
- PyTorch and CUDA versions,
- GPU model and memory,
- seed,
- resolved hyperparameters,
- class-weight provenance,
- split references,
- whether the test split was accessed,
- whether tuning was performed.

This metadata is what allows the report to make precise claims and to flag the
`final_b0_20261202` run as incomplete.

---

## 15. Engineering tradeoffs

| Tradeoff | Decision | Consequence |
|---|---|---|
| Five bands vs three-channel stem | Learned 1x1 adapter | Preserves information, adds a small learned projection |
| Native 208x208 vs resize | Native | Preserves geometry, limits batch size flexibility |
| Custom decoder vs official | Custom | Simpler and smaller, but not benchmark-identical |
| Short training vs convergence | 5 epochs | Fast iteration, but not converged |
| Batch size 2 vs larger | 2 | Fits 4 GB GPU, slower and noisier optimisation |
| AMP off vs on | Off | Simpler and more reproducible, uses more memory |
| Single seed vs multi-seed | Single | Feasible, but no variance estimate |
| Test once vs repeated | Once | Honest estimate, but no test-time uncertainty |
| Classical baseline vs DL | Separate | Pedagogical value, but no head-to-head experiment |

---

## 16. Engineering gaps

| Gap | Impact | Status |
|---|---|---|
| `src/evaluation/evaluate.py` empty | Evaluation logic lives in an experiment script | Known |
| `src/training/train.py` placeholder | No single canonical training CLI | Known |
| `src/inference/api.py` empty | Backend uses `predict.py` directly | Known |
| No CI configuration found | Tests are run manually | Not verified |
| No packaging / installable module | Runs from repository root | Known |
| No model registry or versioning | Checkpoint paths are manual | Known |
| Backend per-class metric rounding | Slight inconsistency with D10 JSON | Known |
| No external validation dataset | Generalisation unproven | Scientific gap |
| No multi-seed runs | Variance unknown | Scientific gap |

---

## 17. Summary of engineering contributions

1. A deterministic, audited data pipeline from raw FITS to frozen splits.
2. A validated PyTorch dataset and DataLoader with synchronized augmentation.
3. A modular preprocessing system with E0-E4 profiles and explicit invalid
   handling.
4. A pretrained SegFormer-B0 implementation with a learned five-to-three adapter
   and a custom decoder.
5. An ignore-aware training engine with checkpointing, scheduling, and
   reproducibility metadata.
6. Count-based, ignore-aware segmentation metrics.
7. A standalone inference pipeline for unseen FITS files.
8. A visualisation module with consistent class colours.
9. A FastAPI backend with validation, isolation, status polling, and downloads.
10. A React/Vite frontend for upload, analysis, and result exploration.
11. A 30-module test suite covering data, model, training, metrics, inference,
    and visualisation.
12. A documented experiment history with explicit caveats and incomplete runs.

The engineering is the strongest part of the project. The scientific claims are
deliberately narrower and are documented in
`08_LIMITATIONS_AND_FUTURE_WORK.md`.
