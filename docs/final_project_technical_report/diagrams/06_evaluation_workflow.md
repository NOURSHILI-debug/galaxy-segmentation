# Figure 6 — Evaluation Workflow

Evaluation is count-based and ignore-aware. The official test evaluation was
performed once by D10 on the frozen D9.1 checkpoint.

```mermaid
flowchart TB
  CKPT["D9.1 best.pt<br/>epoch 5<br/>val macro Dice 0.587218"]
  LOAD["load model and checkpoint<br/>rebuild adapter + MiT-B0 + decoder"]
  SPLIT{"Which split?"}
  TRAIN["Training split<br/>2015 samples<br/>used for loss only"]
  VAL["Validation split<br/>432 samples<br/>model selection"]
  TEST["Test split<br/>432 samples<br/>one-time D10 evaluation"]
  PRE["E0 preprocessing<br/>native 208x208<br/>no augmentation"]
  FWD["forward pass<br/>logits [B,4,208,208]"]
  ARG["argmax over 4 classes"]
  EFF["effective pixels<br/>valid_mask AND target != 255"]
  CM["accumulate global 4x4 confusion matrix<br/>counts summed over batches"]
  MET["per-class and macro metrics<br/>Dice, IoU, precision, recall, F1<br/>pixel accuracy"]
  POL["absent-class policy = exclude<br/>undefined metrics reported as null"]
  JSON["test_metrics.json<br/>config, counts, metrics, git, hardware"]

  CKPT --> LOAD --> SPLIT
  SPLIT --> TRAIN
  SPLIT --> VAL
  SPLIT --> TEST
  TRAIN --> PRE
  VAL --> PRE
  TEST --> PRE
  PRE --> FWD --> ARG --> EFF --> CM --> MET --> POL --> JSON
```

## Metric definitions used

For class `c`, with `TP`, `FP`, `FN` computed from the global confusion matrix:

```text
Dice_c      = 2 * TP_c / (2 * TP_c + FP_c + FN_c)
IoU_c       = TP_c / (TP_c + FP_c + FN_c)
Precision_c = TP_c / (TP_c + FP_c)
Recall_c    = TP_c / (TP_c + FN_c)
F1_c        = 2 * Precision_c * Recall_c / (Precision_c + Recall_c)
```

Macro averages are unweighted means over classes with ground-truth support.
Pixel accuracy is the trace of the confusion matrix divided by the number of
effective pixels.

## Why the confusion matrix is accumulated

Batch-level Dice values are not averaged. Each batch contributes counts to a
single global confusion matrix, and metrics are computed once from the summed
matrix. This avoids giving small batches or rare-class batches the same weight
as large ones.

## Evaluation boundary

- D10 is the only official test-set evaluation in the repository.
- D11 computed descriptive per-sample predictions and metrics on the frozen test
  split for visualisation and error analysis. These are explicitly **not** the
  official D10 metrics and did not change the checkpoint.
- D13.3 and D13.4 did not produce real validation results. Their comparison
  files contain expected or hypothetical values only.
