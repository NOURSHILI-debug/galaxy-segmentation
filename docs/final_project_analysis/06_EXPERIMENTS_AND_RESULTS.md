# Experiments and Results

## Metric definitions

- **Dice:** `2TP/(2TP+FP+FN)`; equals F1 for a binary class.
- **IoU:** `TP/(TP+FP+FN)`.
- **Pixel accuracy:** effective correct pixels divided by all effective pixels.
- **Macro Dice/IoU:** mean over classes present in the ground truth.
- **Recall:** `TP/(TP+FN)`.
- **Precision:** `TP/(TP+FP)`.

Ignore and invalid pixels are removed before confusion matrices and metrics.

## Verified experiment inventory

| Experiment | Date | Architecture | Epochs | Key config | Metric | Status |
|---|---|---|---:|---|---|---|
| D8 pilot | 2026-05-23 artifact | SegFormer-B0/5->3 | 2 | Unweighted CE+Dice | Val Dice 0.390861 | Verified pilot |
| D9A weighted | 2026-05-24 artifact | SegFormer-B0/5->3 | 5 | Weighted CE+Dice | Val Dice 0.564972 | Verified, resume caveat |
| D9.1 confirmation | 2026-11-24 | SegFormer-B0/5->3 | 5 | Weighted CE+Dice | Val Dice 0.587218 | Verified clean baseline |
| D10 test | 2026-11-24 | D9.1 epoch-5 checkpoint | n/a | 432 test samples | Test Dice 0.606334 | Verified official test |
| D11 | 2026-11-26 | D9.1 checkpoint | n/a | Frozen test/val visualization | Descriptive only | Verified |
| D13.4 smoke | 2026-11-27 | SegFormer-B0/5->3 | 1 | 5 training samples | Val Dice 0.216243 | Pipeline smoke |
| D13 no_aug | 2026-11-27 | SegFormer-B0/5->3 | 1 | 20 training samples | Val Dice 0.206423 | Pipeline smoke |
| D13.5 sampling | 2026-12-02 | SegFormer-B0/5->3 | 1 | uniform/bar/weighted | 0.421669/0.259407/0.322550 | 1-epoch smoke, not optimized |

## D10 official test results

These values come directly from `test_metrics.json`.

| Metric | Value |
|---|---:|
| Samples | 432 |
| Effective pixels | 3,283,687 |
| Pixel accuracy | 0.8313472021 |
| Macro Dice/F1 | 0.6063342834 |
| Macro IoU | 0.4621523333 |

| Class | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| Core | 0.512678 | 0.344699 | 0.498587 | 0.527589 |
| Bar | 0.431649 | 0.275225 | 0.799720 | 0.295599 |
| Arms | 0.901585 | 0.820805 | 0.835455 | 0.979083 |
| Stars | 0.579425 | 0.407881 | 0.437570 | 0.857378 |

## Confusion matrix

Rows are ground truth; columns are predictions.

| GT \ Pred | Core | Bar | Arms | Stars |
|---|---:|---:|---:|---:|
| Core | 1,941 | 1,714 | 16 | 8 |
| Bar | 1,815 | 208,898 | 495,055 | 925 |
| Arms | 137 | 50,528 | 2,515,919 | 3,085 |
| Stars | 0 | 74 | 446 | 3,126 |

The 495,055 Bar-as-Arms count is the clearest measured failure.

## Interpretation

Arms have high recall and Dice because they occupy many pixels and their morphology is extensive. Bar recall is low because many true Bar pixels are assigned to Arms. Pixel accuracy is misleadingly strong because the dominant Arms class contributes most effective pixels.

Core and Stars show moderate Dice and high uncertainty due to tiny support. Bar precision is high but recall low: when Bar is predicted, it is often correct, but many true Bar pixels are missed.

## D13 status

### D13.1

The historical baseline and class distribution audit is complete.

### D13.2

CE, Dice, focal, Tversky, and combined losses are implemented. Current tests cover raw 255, valid masks, batch sizes, all-invalid batches, and gradient behavior. Full 5-epoch comparative training is absent.

### D13.3

Synchronized augmentation and training-only sampling are implemented. Full 5-epoch augmentation and sampling comparisons are absent.

### D13.4

Only candidate configs, pipeline smoke runs, and reports exist. No stage-A-D 5-epoch empirical optimization and no multi-seed evidence exist. One report that says there is no GPU is stale: direct environment verification found an RTX 3050 Laptop GPU.

### D13.5

One-epoch uniform/bar-presence/weighted runs exist. They are pipeline evidence, not comparative optimization.

## Visual evidence

The D11 directory contains a class legend, confusion matrix, per-class precision/recall and Dice/IoU charts, and test/validation example grids. These are suitable for a presentation when labeled as qualitative or descriptive. The official D10 metrics remain the frozen count-based aggregate metrics.
