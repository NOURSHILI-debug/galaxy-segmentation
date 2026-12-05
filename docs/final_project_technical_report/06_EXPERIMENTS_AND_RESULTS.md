# 06 — Experiments and Results

This document is the factual record of what was run, what was measured, and what
was not. It separates real experiments from planning artifacts and incomplete
runs. All values are copied from repository artifacts.

---

## 1. Experiment inventory

| Run | Type | Epochs | Best val macro Dice | Best epoch | Official test | Status |
|---|---|---:|---:|---:|---|---|
| D8 | Unweighted pilot | 2 | 0.3908609148608032 | 2 | No | Complete |
| D9A | Weighted pilot | 5 | 0.564972 | 4 | No | Complete, resume caveat |
| D9.1 | Clean confirmation | 5 | **0.5872183223848647** | 5 | No | Complete |
| D10 | Official test evaluation | — | — | — | **Yes (432)** | Complete, one time |
| D11 | Visualisation, error analysis, inference | — | — | — | Descriptive only | Complete |
| D12 | Comparative analysis | — | — | — | Reference only | Complete |
| D13.5d | Sampling screen | 1 per strategy | 0.4217 / 0.2594 / 0.3225 | 1 | No | Screening only |
| D13.3 | Augmentation/sampling plan | — | — | — | No | **Not launched** |
| D13.4 | Final B0 selection plan | — | — | — | No | **Not launched** |
| `final_b0_20261202` | Intended final run | 5 configured | 0.4717 at epoch 3 | 3 | No | **Interrupted** |

Common setup for D8, D9A, D9.1, D13.5d:

```text
Architecture: SegFormer-B0 + pretrained MiT-B0 + 5-to-3 adapter
Input: 5-band FITS, 208x208
Preprocessing: E0 percentile normalisation
Splits: frozen D4, train 2015 / val 432 / test 432
Seed: 42
Optimizer: AdamW, lr 6e-5, weight decay 0.01
Batch size: 2
Gradient clipping: 1.0
AMP: false
Scheduler: ReduceLROnPlateau(max, 0.5, 2, 1e-7)
Ignore index: 255
Absent-class policy: exclude
Selection: validation macro Dice
```

---

## 2. D8 — unweighted pilot

### 2.1 Purpose

D8 tested whether the five-to-three adapter could be trained end-to-end with a
pretrained MiT-B0 encoder, and whether the pipeline produced finite, usable
segmentation outputs.

### 2.2 Configuration

| Item | Value |
|---|---|
| Epochs | 2 |
| Loss | Unweighted CE + Dice |
| Sampling | Uniform |
| Augmentation | `no_aug` |
| Batch size | 2 |
| Learning rate | 6e-5 |
| Test accessed | No |

### 2.3 Result

| Metric | Value |
|---|---:|
| Best val macro Dice | 0.3908609148608032 |
| Best epoch | 2 |
| Val macro IoU | 0.295183 |
| Val pixel accuracy | 0.772044 |

D8 established feasibility. It is not a competitive baseline because it trained
for only two epochs and used no class weighting.

---

## 3. D9A — weighted pilot

### 3.1 Purpose

D9A tested training-only class-weighted CE + Dice to improve rare-class
behaviour.

### 3.2 Configuration

| Item | Value |
|---|---|
| Epochs | 5 |
| Loss | Weighted CE + Dice |
| Class weights | `[1.0348117735499913, 0.25, 0.25, 1.0]` |
| Sampling | Uniform |
| Augmentation | `no_aug` |
| Test accessed | No |

### 3.3 Result

| Metric | Value |
|---|---:|
| Best val macro Dice | 0.564972 |
| Best epoch | 4 |
| Val macro IoU | 0.420634 |
| Val pixel accuracy | 0.796431 |

### 3.4 Reproducibility caveat

D9A was interrupted and resumed. The D12 report notes that the shuffle-generator
state was not restored on resume. This means the exact sample order after the
resume may differ from an uninterrupted run. D9A is therefore weaker
reproducibility evidence than D9.1, which ran uninterrupted.

The D9A result should be cited as a pilot, not as the final baseline.

---

## 4. D9.1 — clean confirmation run

### 4.1 Purpose

D9.1 repeated the D9A configuration without interruption to provide a clean,
reproducible confirmation.

### 4.2 Configuration

| Item | Value |
|---|---|
| Epochs | 5 |
| Loss | Weighted CE + Dice |
| Class weights | `[1.0348117735499913, 0.25, 0.25, 1.0]` |
| Sampling | Uniform |
| Augmentation | `no_aug` |
| Batch size | 2 |
| Learning rate | 6e-5 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| AMP | false |
| Test accessed | No |
| Peak GPU memory | 183.25 MB |

### 4.3 Validation progression

| Epoch | Val macro Dice |
|---:|---:|
| 1 | 0.37815 |
| 2 | 0.34852 |
| 3 | 0.48420 |
| 4 | 0.56991 |
| 5 | **0.5872183223848647** |

The best score is at epoch 5. The curve had not clearly plateaued, which
suggests that longer training could improve validation performance. That
hypothesis was not tested in a completed run.

### 4.4 Checkpoint

The selected checkpoint is:

```text
experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt
```

Metadata:

| Field | Value |
|---|---|
| Epoch | 5 |
| Best val macro Dice | 0.5872183223848647 |
| Test split accessed | false |
| Seed | 42 |
| Git HEAD | `e7a759d96c6bc50673d1953e11339da8cdc22a7e` |

---

## 5. D10 — official test evaluation

### 5.1 Protocol

D10 loaded the frozen D9.1 `best.pt` checkpoint and evaluated it once on the
frozen test split. No tuning, checkpoint selection, or preprocessing change was
performed on the test set.

| Field | Value |
|---|---|
| Experiment | `d10_final_evaluation_20261124` |
| Checkpoint | D9.1 `best.pt` |
| Checkpoint epoch | 5 |
| Split | test |
| Samples | 432 |
| Batches | 216 |
| Effective pixels | 3,283,687 |
| Elapsed | 31.47 s |
| Peak GPU memory | 77.63 MB |
| Test split accessed | true |
| Tuning performed | **false** |

### 5.2 Global metrics

| Metric | Value |
|---|---:|
| Macro Dice | 0.6063342833945118 |
| Macro F1 | 0.6063342833945118 |
| Macro IoU | 0.462152333316027 |
| Macro precision | 0.6428329697869394 |
| Macro recall | 0.6649123096031851 |
| Pixel accuracy | 0.8313472020932567 |

### 5.3 Per-class metrics

| Class | Dice | IoU | Precision | Recall | Support | Predicted support |
|---|---:|---:|---:|---:|---:|---:|
| Core | 0.5126782884310618 | 0.34469898774640384 | 0.49858720780888777 | 0.5275890187550965 | 3,679 | 3,893 |
| Bar | 0.4316489084178542 | 0.27522466795518896 | 0.799719769997014 | **0.29559936209924254** | 706,693 | 261,214 |
| Arms | **0.901584542845906** | **0.8208046754748325** | 0.835454912540064 | 0.9790829091217584 | 2,569,669 | 3,011,436 |
| Star | 0.5794253938832252 | 0.4078810020876827 | 0.4375699888017917 | 0.857377948436643 | 3,646 | 7,144 |

### 5.4 Confusion matrix

Rows are ground truth; columns are prediction. Order: core, bar, arms, star.

| GT / Pred | Core | Bar | Arms | Star |
|---|---:|---:|---:|---:|
| **Core** | 1,941 | 1,714 | 16 | 8 |
| **Bar** | 1,815 | 208,898 | **495,055** | 925 |
| **Arms** | 137 | 50,528 | 2,515,919 | 3,085 |
| **Star** | 0 | 74 | 446 | 3,126 |

### 5.5 Interpretation

- **Arms** are segmented very well: Dice 0.902, recall 0.979. The model rarely
  misses arm pixels.
- **Bar** is the weak class: Dice 0.432, recall 0.296. High precision (0.800)
  means the model is conservative: when it predicts bar it is often correct, but
  it misses most true bar pixels.
- The dominant error is **bar predicted as arms**: 495,055 pixels. This is
  70.0% of all bar support.
- **Arms predicted as bar** is much smaller: 50,528 pixels.
- **Core** has moderate Dice 0.513 but low support (3,679 pixels). It is confused
  with bar (1,714 pixels).
- **Star** has high recall 0.857 but low precision 0.438, with 4,018 false
  positives. Compact bright sources and arm/background regions are likely
  confusable.

### 5.6 Statistical caution

These metrics come from a single checkpoint, a single seed, and a single 432-
sample test split. No confidence intervals or multi-seed variance are reported.
Differences of a few percentage points should not be treated as meaningful.

---

## 6. D11 — visualisation, error analysis, and inference

### 6.1 Scope

D11 added:

- a reusable four-panel visualisation module,
- deterministic qualitative sample selection,
- descriptive per-sample metrics,
- an error-analysis table and charts,
- a standalone inference CLI for unseen FITS files.

D11 did **not** rerun D10, change the checkpoint, or tune the model.

### 6.2 Visualisation

`src/visualization/galaxy_viz.py` produces:

- original display composite,
- ground-truth mask,
- predicted mask,
- overlay,
- class legend.

Fixed class colours:

| Class | RGB |
|---|---|
| Core | `(229, 57, 53)` red |
| Bar | `(251, 140, 0)` orange |
| Arms | `(0, 188, 212)` cyan |
| Star | `(253, 216, 53)` yellow |
| Ignore / invalid | `(26, 26, 26)` dark neutral |

The display composite uses documented positional bands `[1, 2, 3]` for
visualisation only. It is not a physical colour claim.

### 6.3 Error analysis table

| Observed problem | Class | Evidence | Possible explanation | Limitation |
|---|---|---|---|---|
| Bar low recall | Bar | Recall 0.296, Dice 0.432, 495,055 bar pixels predicted as arms | Bar-arm boundary ambiguity, elongated morphology, class weighting helped but bar remains hard | Single checkpoint/seed; descriptive examples only |
| Bar-arm confusion | Bar, Arms | GT bar to arms 495,055; GT arms to bar 50,528 | Adjacent/overlapping structures, annotation ambiguity | No causal ablation |
| Core confused with bar | Core | GT core to bar 1,714; recall 0.528; support 3,679 | Small core extent near bar; low support | Very low support, noisy |
| Star false positives / misses | Star | Precision 0.438, recall 0.857, support 3,646; 4,018 false positives | Compact bright sources resemble stars; arm/background false positives | Low support; precision limited |
| Arms overprediction into bar | Arms | Dice 0.902 but large bar-to-arms flow; arms precision 0.835 | Dominant class; model favours arms in ambiguous bar regions | Class imbalance and annotation overlap |

The table deliberately separates observations from hypotheses. No causal claim
is made.

### 6.4 Inference demo

D11 created a synthetic five-band FITS file to demonstrate the inference
pipeline. It is **not** a real galaxy and is **not** part of the D4 splits. The
demo proves that the pipeline runs end-to-end on an unseen file; it does not
prove scientific accuracy on new data.

### 6.5 Test evidence

D11 reports:

```text
Ran 4 tests in 9.294s - OK
Ran 450 tests in 30.314s - OK (skipped=2), EXIT=0
```

This is evidence that the D11 additions did not break the existing test suite.

---

## 7. D12 — comparative analysis

### 7.1 Scope

D12 is an analysis and documentation task. It did not train, rerun D10, or
modify checkpoints or splits.

### 7.2 Validation comparison

| Run | Macro Dice | Macro IoU | Pixel accuracy | Best epoch |
|---|---:|---:|---:|---:|
| D8 | 0.390861 | 0.295183 | 0.772044 | 2 |
| D9A | 0.564972 | 0.420634 | 0.796431 | 4 |
| D9.1 | **0.587218** | **0.442541** | **0.807718** | 5 |

### 7.3 Improvement analysis

| Comparison | Old | New | Absolute delta | Relative |
|---|---:|---:|---:|---:|
| D8 to D9A val macro Dice | 0.390861 | 0.564972 | +0.174111 | +44.55% |
| D9A to D9.1 val macro Dice | 0.564972 | 0.587218 | +0.022246 | +3.94% |
| D8 to D9.1 val macro Dice | 0.390861 | 0.587218 | +0.196357 | +50.24% |
| D9.1 val to D10 test | 0.587218 | 0.606334 | +0.019116 | +3.26% |

### 7.4 Correct interpretation

- The D8-to-D9.1 gain is large but confounded by epoch count and class
  weighting. It is an association, not a single-variable causal result.
- The D9.1 validation-to-test difference is small and positive. It is plausible
  split variance, not proof of generalisation.
- D9A has a resume caveat, so D9.1 is the stronger reproducibility evidence.

### 7.5 Verification

D12 verified the D10 metrics against `test_metrics.json` by SHA256:

```text
dbb7794e53114a7fc73db3d44bb1e3b5ffe61693f30c2137c4a5b6134ebd8221
```

It also asserts that no checkpoints, splits, or prior artifacts were modified.

---

## 8. D13 — optimisation attempts

### 8.1 D13.5d sampling benchmark

Real GPU run, one epoch per strategy, same D9.1 CE+Dice configuration:

| Strategy | Best val macro Dice | Best epoch |
|---|---:|---:|
| Uniform | 0.4216686851000393 | 1 |
| Bar-presence | 0.25940663654623963 | 1 |
| Weighted | 0.3225499687984989 | 1 |

The GPU preflight recorded:

```json
"cuda_available": true,
"gpu": "NVIDIA GeForce RTX 3050 Laptop GPU",
"batch_shape": [1, 5, 208, 208],
"logits_shape": [1, 4, 208, 208],
"forward_finite": true
```

This is a screening result. Uniform sampling performed best in this short run,
but one epoch is not enough to select a sampling strategy.

### 8.2 D13.3 — not launched

The D13.3 comparison JSON describes augmentation and sampling experiments. Its
metrics are expected or hypothetical. It must not be cited as a measured result.

### 8.3 D13.4 — not launched

The D13.4 selection document explicitly states that the execution environment
had no GPU available and that full training experiments could not be completed.
The selection is based on expected metric ranges, not measurements. It must not
be cited as a final model selection.

### 8.4 Why this matters

It is easy to accidentally present D13.3/D13.4 tables as results because they
contain numbers. They are planning artifacts. The report's rule is: if the
artifact does not contain a real `summary.json` with a real history and a real
checkpoint, it is not a result.

---

## 9. `final_b0_20261202` — incomplete run

### 9.1 Configuration

| Item | Value |
|---|---|
| Epochs configured | 5 |
| Batch size | 2 |
| Learning rate | 6e-5 |
| Device | CUDA |
| Augmentation | `no_aug` |
| Sampling | Uniform |
| Checkpoint directory | `experiments/segformer/final_b0_20261202/checkpoints` |

### 9.2 Logged epochs

| Epoch | Train loss | Val macro Dice | Improved |
|---:|---:|---:|---|
| 1 | 1.3391 | 0.382337628035817 | Yes |
| 2 | 1.0970 | 0.35864017916154634 | No |
| 3 | 1.0117 | 0.47172568326228453 | Yes |

### 9.3 Status

Only three epochs were logged. There is no `summary.json`. The run is
incomplete/interrupted. It must not be reported as the final model, and its
epoch-3 value must not be compared to the five-epoch D9.1 result as if it were a
finished run.

---

## 10. What the results support

### 10.1 Supported claims

1. The pipeline trains and evaluates end-to-end on real FITS data.
2. Transfer learning with a pretrained MiT-B0 encoder produces usable four-class
   segmentation.
3. The D9.1 checkpoint achieves 0.587 validation macro Dice and 0.606 test macro
   Dice.
4. Arms are segmented strongly (Dice 0.902, recall 0.979).
5. Bar recall is the dominant failure (0.296; 495,055 bar-to-arms errors).
6. The one-time test protocol was respected: no test access during training, no
   tuning after test.

### 10.2 Unsupported claims

1. That the model is fully trained or converged.
2. That SegFormer-B0 is better than U-Net, DeepLabV3+, or Mask2Former on this
   dataset.
3. That astronomy-aware preprocessing beyond E0 improves results.
4. That class weighting alone caused the D8-to-D9.1 improvement.
5. That focal, Tversky, augmentation, or weighted sampling improve results.
6. That the model generalises to other surveys or telescopes.
7. That the system is production-ready.
8. That D13.3/D13.4 produced measured results.
9. That the incomplete `final_b0_20261202` run is the final model.

---

## 11. Result artifacts

| Artifact | Path |
|---|---|
| D8 summary | `experiments/segformer/d8_pilot_5ch_adapter_20260523/pilot_summary.json` |
| D9.1 summary | `experiments/segformer/d9_expA_confirmation_20261124/full/summary.json` |
| D9.1 metadata | `experiments/segformer/d9_expA_confirmation_20261124/full/experiment_meta.json` |
| D9.1 checkpoint | `experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt` |
| D10 test metrics | `experiments/segformer/d10_final_evaluation_20261124/test_metrics.json` |
| D11 report | `experiments/segformer/d11_visualization_inference_20261126/D11_REPORT.md` |
| D11 error table | `experiments/segformer/d11_visualization_inference_20261126/error_analysis_table.json` |
| D12 report | `experiments/segformer/d12_comparative_analysis_20261126/D12_REPORT.md` |
| D12 official copy | `experiments/segformer/d12_comparative_analysis_20261126/official_test_results.json` |
| D13.5d sampling | `experiments/segformer/d13_5d_sampling/` |
| Incomplete final run | `experiments/segformer/final_b0_20261202/` |

---

## 12. One-table summary for a slide

| Item | Value |
|---|---:|
| Training samples | 2,015 |
| Validation samples | 432 |
| Test samples | 432 |
| Classes | 4 + ignore |
| Best validation macro Dice | 0.5872 |
| Test macro Dice | 0.6063 |
| Test macro IoU | 0.4622 |
| Test pixel accuracy | 0.8313 |
| Best class (arms) Dice | 0.9016 |
| Weakest class (bar) Dice | 0.4316 |
| Bar recall | 0.2956 |
| Dominant error | Bar to arms, 495,055 pixels |
