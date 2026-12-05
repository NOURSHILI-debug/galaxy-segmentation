# 01 — Project Overview

**Project:** Galaxy Structure Segmentation with SegFormer-B0
**Authors:** Nour Shili and Sourour Jaouadi
**Document type:** Technical report and defense knowledge base
**Repository:** `galaxy-segmentation`
**Report date:** December 2026

---

## 1. Purpose of this document

This document set explains, from verified source code and experiment artifacts,
what the Galaxy Structure Segmentation project actually implements, what was
actually trained and evaluated, what the measured results are, and what remains
unverified or incomplete. It is written to support three uses:

1. a university technical report,
2. a presentation to a professor,
3. an oral defense where precise, defensible answers matter.

The guiding rule is simple: **every technical claim is traceable to a file,
function, configuration value, or experiment artifact in the repository.**
Where the evidence does not exist, the report says so instead of filling the gap
with plausible-sounding claims.

---

## 2. Evidence classification legend

The same labels are used throughout the report.

| Label | Meaning |
|---|---|
| **Implemented** | The behaviour exists in source code. |
| **Unit-tested** | A test module exercises the behaviour in isolation. |
| **Integration-tested** | Multiple real components are exercised together. |
| **Smoke-tested** | A short end-to-end run confirms the pipeline executes. |
| **Trained** | A real optimisation run produced a checkpoint. |
| **Evaluated** | Metrics were computed on a real held-out split. |
| **Hypothetical** | A document or JSON describes intended results that were not produced. |

A component can be implemented and unit-tested without ever having been trained
on the full dataset. Conversely, a result can be evaluated without the
surrounding application being production-ready. The report keeps these
dimensions separate.

---

## 3. Executive summary

The project builds a complete, reproducible semantic segmentation pipeline for
five-band astronomical FITS images of galaxies. The pipeline predicts four
structures per pixel:

- **Core** (galaxy center),
- **Bar**,
- **Arms**,
- **Stars**.

Raw mask value `0` is treated as **ignore**, not as a background class, because
the benchmark documentation defines it as "no relevant data." The model therefore
has four trainable classes and an ignore index of `255`.

The architecture is SegFormer-B0 with a pretrained NVIDIA MiT-B0 encoder, a
learnable 1x1 convolution that adapts five input bands to the three channels the
pretrained stem expects, and a custom lightweight MLP decoder that returns raw
logits at the native 208x208 resolution.

The strongest verified run is **D9.1**, trained for five epochs with a
training-only class-weighted cross-entropy plus Dice loss. It reached a
validation macro Dice of **0.5872** at epoch 5. The frozen checkpoint was then
evaluated exactly once on the held-out test split by **D10**, producing:

| Metric | Test value |
|---|---:|
| Macro Dice / macro F1 | **0.6063** |
| Macro IoU | **0.4622** |
| Pixel accuracy | **0.8313** |
| Macro precision | **0.6428** |
| Macro recall | **0.6649** |
| Test samples | 432 |
| Effective pixels | 3,283,687 |

Per-class test behaviour is strongly uneven:

| Class | Dice | IoU | Precision | Recall | Support |
|---|---:|---:|---:|---:|---:|
| Core | 0.5127 | 0.3447 | 0.4986 | 0.5276 | 3,679 |
| Bar | 0.4316 | 0.2752 | 0.7997 | **0.2956** | 706,693 |
| Arms | **0.9016** | **0.8208** | 0.8355 | 0.9791 | 2,569,669 |
| Star | 0.5794 | 0.4079 | 0.4376 | 0.8574 | 3,646 |

The dominant error is **bar-to-arms confusion**: 495,055 ground-truth bar pixels
were predicted as arms. The model finds arms very well but misses roughly 70% of
bar pixels. This is the central scientific limitation of the current result.

The project also includes a FastAPI backend and a React/Vite frontend
("GALAXY LAB") that wrap the inference function, plus a full visualisation and
error-analysis layer. These are engineering contributions, not evidence of
production readiness.

---

## 4. Research question

The repository states the research question as:

> To what extent does astronomy-aware preprocessing improve SegFormer-B0
> segmentation of faint galaxy structures?

This question is important because the answer is **not yet established** by the
experiments performed. The reported final run uses only the E0 profile
(percentile normalisation). E1, E2, E3, and E4 exist as configurable options,
but no controlled comparison of preprocessing profiles was trained and
evaluated. The report therefore treats the research question as **open** and
describes preprocessing as implemented and justified, not as experimentally
proven to improve results.

The project does answer a narrower, engineering-level question with evidence:

> Can a reproducible five-band FITS segmentation pipeline be built around a
> pretrained three-channel SegFormer-B0 encoder, trained on frozen splits, and
> evaluated honestly on a held-out test set?

The answer is yes, with the caveats documented in this report.

---

## 5. Problem formulation

Let an input image be a five-band tensor

```text
X in R^(5 x H x W),  H = W = 208
```

and let the target be a label map

```text
Y in {0, 1, 2, 3, 255}^(H x W)
```

where `255` marks ignored pixels. The model learns a function

```text
f_theta: R^(5 x H x W) -> R^(4 x H x W)
```

that produces four logits per pixel. The predicted class is

```text
y_hat(h, w) = argmax_c f_theta(X)(c, h, w)
```

Training minimises a combined cross-entropy and Dice objective over the
effective pixel set

```text
E = {(h, w) : valid_mask(h, w) = 1 and Y(h, w) != 255}
```

The valid mask is `True` only where every selected band is finite. Ignored and
invalid pixels never contribute to the loss or to the metrics.

---

## 6. System at a glance

```text
Raw FITS image + mask
        |
        v
Manifest and deterministic audit
        |
        v
Frozen stratified split: train 2015 / val 432 / test 432
        |
        v
GalaxySegmentationDataset
  - 5-band FITS loading
  - E0 percentile normalisation per band
  - mask decoding to 4 classes + ignore
  - optional synchronized augmentation (train only)
        |
        v
DataLoader with explicit seed and optional weighted sampling
        |
        v
FiveToThreeConvAdapter (1x1 Conv2d, 5 -> 3)
        |
        v
Pretrained MiT-B0 encoder (4 hierarchical stages)
        |
        v
Custom MLP decoder (project, resize, concat, fuse, classify, upsample)
        |
        v
Raw logits [B, 4, 208, 208]
        |
        +--> CE + Dice training loss
        |
        +--> argmax -> metrics, visualisation, inference
```

The complete architecture is shown in
[`diagrams/01_full_project_architecture.md`](diagrams/01_full_project_architecture.md).

---

## 7. Dataset at a glance

| Property | Value | Evidence |
|---|---|---|
| Source | NASA Galaxy Segmentation benchmark dataset | `dataset/metadata/class_mapping.json` provenance URL |
| Matched samples | 2,879 | `dataset/metadata/split_summary.json` |
| Image file | Five 2D floating-point image HDUs | `src/data/fits_loader.py` |
| Documented band order | `g, r, i, z, y` | `configs/dataset.yaml` |
| Band identity header-verified | **No** | `BAND_ORDER_IS_HEADER_VERIFIED = False` |
| Mask file | One integer data HDU | `src/data/fits_loader.py` |
| Native spatial size | 208 x 208 | `dataset/metadata/split_summary.json` |
| Raw label values | `0, 1, 2, 3, 4` | `dataset/metadata/audit_summary.json` |
| Training classes | 4 | `src/data/mask_decoder.py` |
| Ignore index | 255 | `src/data/mask_decoder.py` |

Label mapping:

| Raw value | Meaning | Training ID |
|---:|---|---:|
| 0 | No relevant data | 255 (ignore) |
| 1 | Galaxy center or core | 0 |
| 2 | Galaxy bar | 1 |
| 3 | Galaxy arms | 2 |
| 4 | Star | 3 |

The split is stratified by **class presence**, not by pixel count. The dataset
is therefore balanced in the weak sense that rare structures appear across
splits, but remains severely imbalanced in pixel frequency.

---

## 8. Model at a glance

| Component | Choice |
|---|---|
| Encoder | Pretrained NVIDIA MiT-B0 (`nvidia/mit-b0`) |
| Encoder hidden sizes | `[32, 64, 160, 256]` |
| Input adaptation | Learnable 1x1 Conv2d, 5 to 3 channels |
| Decoder | Custom SegFormer-style MLP decoder |
| Decoder dimension | 256 |
| Fusion | 1x1 Conv2d + BatchNorm2d + GELU + Dropout2d(0.1) |
| Output | 4 logits at 208x208, then bilinear upsample |
| Loss | Cross-entropy + Dice |
| Ignore handling | `ignore_index=255`, valid-mask exclusion |
| Selection metric | Validation macro Dice |

The decoder is **not** the official SegFormer decode head. It follows the same
high-level idea (per-stage projection, resize to a common grid, concatenation,
fusion, classification) but is implemented directly in
`src/models/segformer.py`. This distinction should be stated clearly in any
defense.

---

## 9. Training at a glance

The final reported run is D9.1.

| Hyperparameter | Value |
|---|---|
| Seed | 42 |
| Epochs | 5 |
| Batch size | 2 |
| Optimizer | AdamW |
| Learning rate | 6e-5 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| AMP | Disabled |
| Scheduler | ReduceLROnPlateau (max, 0.5, patience 2, min_lr 1e-7) |
| Augmentation | `no_aug` |
| Sampling | Uniform |
| Loss | CE + Dice, weight 1.0 each |
| Class weights | `[1.0348, 0.25, 0.25, 1.0]`, training split only |
| Checkpoint selection | Best validation macro Dice |
| Test split accessed during training | No |

---

## 10. Results at a glance

### Validation progression

| Run | Purpose | Epochs | Best val macro Dice | Best epoch |
|---|---|---:|---:|---:|
| D8 | Unweighted pilot | 2 | 0.390861 | 2 |
| D9A | Weighted-loss pilot | 5 | 0.564972 | 4 |
| D9.1 | Clean confirmation | 5 | **0.587218** | 5 |

D9.1 per-epoch validation macro Dice:

```text
epoch 1: 0.37815
epoch 2: 0.34852
epoch 3: 0.48420
epoch 4: 0.56991
epoch 5: 0.58722
```

### Official test result (D10)

| Metric | Value |
|---|---:|
| Macro Dice | 0.6063342833945118 |
| Macro IoU | 0.462152333316027 |
| Pixel accuracy | 0.8313472020932567 |
| Macro precision | 0.6428329697869394 |
| Macro recall | 0.6649123096031851 |
| Samples | 432 |
| Effective pixels | 3,283,687 |
| Checkpoint epoch | 5 |
| Tuning performed | No |

The test macro Dice is slightly higher than the validation macro Dice
(+0.0191, +3.26% relative). This is plausible split variance. It is **not**
proof of generalisation beyond this dataset, and it is not a second independent
test.

### D13.5d sampling benchmark

A one-epoch controlled sampling comparison produced:

| Strategy | Best val macro Dice (1 epoch) |
|---|---:|
| Uniform | 0.4216686851000393 |
| Bar-presence weighted | 0.25940663654623963 |
| Weighted | 0.3225499687984989 |

These are single-epoch screening results, not final model selection. They show
that the sampling variants tested did not beat uniform sampling in that short
run. They do not establish that sampling strategies are useless.

### Runs that must not be reported as final

- `experiments/segformer/final_b0_20261202`: only 3 of 5 configured epochs were
  logged and no `summary.json` exists. It is an incomplete/interrupted run.
- D13.3 and D13.4 comparison files contain expected or hypothetical values and
  explicitly state that the experiments were not launched. They must never be
  presented as measured results.

---

## 11. Key findings

1. **The pipeline is real and reproducible.** The data path, splits, preprocessing,
   model, training engine, metrics, and inference path are implemented and
   covered by tests.

2. **Transfer learning works on this task.** Fine-tuning MiT-B0 with a learned
   input adapter produces usable four-class segmentation. Arms are segmented
   strongly (Dice 0.902).

3. **The bar class is the main failure mode.** Bar recall is only 0.296, with
   495,055 bar pixels predicted as arms. This is the number to lead with when
   discussing limitations.

4. **Class weighting is associated with a large validation gain.** D8 (unweighted)
   reached 0.391; D9.1 (weighted) reached 0.587. The comparison is confounded by
   different epoch counts and the D9A resume caveat, so the report describes an
   association, not a causal proof.

5. **The preprocessing research question is not answered.** Only E0 was used in
   the reported run. No E0-versus-E1/E2/E4 ablation was trained and evaluated.

6. **The application layer exists but is not production-ready.** The FastAPI
   backend and React frontend demonstrate the inference workflow; they do not
   make the model clinically or scientifically validated.

---

## 12. Repository map

| Path | Role |
|---|---|
| `src/data/` | FITS loading, mask decoding, manifest, audit, splits, dataset, DataLoader |
| `src/preprocessing/` | E0-E4 pipeline, normalisation, augmentation |
| `src/models/` | SegFormer-B0, input adapter |
| `src/training/` | Losses, engine, checkpointing, reproducibility |
| `src/evaluation/` | Metrics, official evaluation script |
| `src/inference/` | Unseen-FITS prediction CLI and API |
| `src/visualization/` | Four-panel figures, colour maps, overlays |
| `src/classical_cv/` | Classical CV baseline components (separate from SegFormer) |
| `configs/` | Training, preprocessing, model, loss, metrics, dataset, augmentation |
| `dataset/metadata/` | Manifest, split CSV files, audit summaries, class mapping |
| `experiments/segformer/` | D8-D13 experiment artifacts, checkpoints, reports |
| `backend/` | FastAPI service for inference |
| `frontend/` | React/Vite GALAXY LAB interface |
| `tests/` | 30 test modules covering data, preprocessing, model, training, metrics, inference |
| `docs/` | Existing design and analysis documents |
| `docs/final_project_technical_report/` | This report |

---

## 13. Evidence status of major components

| Component | Implemented | Tested | Trained/evaluated |
|---|---|---|---|
| FITS loader | Yes | Yes | Used on 2,879 samples |
| Mask decoder | Yes | Yes | Used on full dataset |
| Manifest and audit | Yes | Yes | Generated for 2,879 samples |
| Stratified split | Yes | Yes | Frozen artifacts exist |
| E0 preprocessing | Yes | Yes | Used in D8/D9A/D9.1 |
| E1/E2/E4 preprocessing | Yes | Yes (unit) | **Not trained in reported run** |
| E3 CLAHE | Config exists | Guarded by OpenCV check | Not run |
| Augmentation | Yes | Yes | Not used in D9.1 (`no_aug`) |
| Weighted sampling | Yes | Yes | D13.5d one-epoch screen only |
| SegFormer-B0 model | Yes | Yes | Trained in D8/D9A/D9.1 |
| CE+Dice loss | Yes | Yes | Used in D8/D9A/D9.1 |
| Focal/Tversky losses | Yes | Yes (unit) | Not part of reported final run |
| Training engine | Yes | Yes | Used in D8/D9A/D9.1 |
| Checkpointing | Yes | Yes | `best.pt` exists |
| Metrics | Yes | Yes | D10 official test |
| `src/evaluation/evaluate.py` | **Empty (0 lines)** | No | D10 evaluation script is external |
| Inference | Yes | Yes | D11 demo |
| Visualisation | Yes | Yes | D11 outputs |
| Backend | Yes | Backend tests | Smoke-tested |
| Frontend | Yes | Build exists | Not formally evaluated |
| D13.3/D13.4 experiments | Scripts/reports exist | No | **Not launched** |
| Final B0 2026-12-02 | Config exists | No | **Interrupted after 3/5 epochs** |

---

## 14. Authorship and contribution note

The repository does not contain a per-file authorship map that can be verified
from source control in this audit. The report therefore describes contributions
by **subsystem** rather than assigning individual credit. Both authors are
listed on the project. Any presentation of individual contribution should be
based on the team's own records, not inferred from the repository.

---

## 15. How to read the rest of the report

| Document | What it answers |
|---|---|
| `02_COMPUTER_VISION_FOUNDATIONS.md` | What segmentation, FITS, transformers, losses, and metrics mean |
| `03_DATASET_AND_PREPROCESSING.md` | How the data was audited, split, loaded, normalised, and augmented |
| `04_MODEL_ARCHITECTURE.md` | How SegFormer-B0, the adapter, and the custom decoder work |
| `05_TRANSFER_LEARNING_AND_FINETUNING.md` | How pretraining and fine-tuning were configured |
| `06_EXPERIMENTS_AND_RESULTS.md` | What was run, what was measured, and what was not |
| `07_ENGINEERING_CONTRIBUTIONS.md` | What software engineering was delivered |
| `08_LIMITATIONS_AND_FUTURE_WORK.md` | What the results do not prove and what to do next |
| `09_COMPLETE_TECHNICAL_REFERENCE.md` | File-by-file, config-by-config reference |
| `10_PROFESSOR_DEFENSE_NOTES.md` | Presentation script and defense Q&A |
| `diagrams/` | Seven Mermaid diagrams of the system and workflows |

---

## 16. One-paragraph summary for a slide

> We built a reproducible five-band galaxy segmentation pipeline around a
> pretrained SegFormer-B0 encoder, a learned 5-to-3 input adapter, and a custom
> MLP decoder. On 2,879 audited FITS samples split 2015/432/432, our best
> five-epoch run reached 0.587 validation macro Dice and 0.606 test macro Dice,
> with strong arm segmentation (Dice 0.902) but weak bar recall (0.296). The
> engineering pipeline is complete and tested; the scientific claim that
> astronomy-aware preprocessing improves segmentation remains open because only
> the E0 profile was trained and evaluated.
