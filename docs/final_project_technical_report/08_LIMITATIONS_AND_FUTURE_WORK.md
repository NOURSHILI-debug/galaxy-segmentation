# 08 — Limitations and Future Work

This document states what the project does **not** prove, why those gaps exist,
and what would be required to close them. It is deliberately conservative. A
strong defense is built on knowing the limits of the evidence.

---

## 1. Summary of the most important limitations

1. **The preprocessing research question is unanswered.** Only E0 was trained
   and evaluated. No controlled E0-vs-E1/E2/E4 comparison exists.
2. **The model is not converged.** Five epochs is a pilot schedule. Validation
   Dice was still improving at the final epoch.
3. **Bar segmentation is weak.** Bar recall is 0.296, and 495,055 bar pixels are
   predicted as arms.
4. **The evaluation is single-seed and single-split.** No variance estimate or
   cross-validation exists.
5. **Core and star metrics are noisy.** Their test support is only 3,679 and
   3,646 pixels.
6. **Band identity is not header-verified.** The order `g, r, i, z, y` is
   documented, not proven from FITS metadata.
7. **The decoder is custom, not official SegFormer.** It is SegFormer-style, not
   benchmark-identical.
8. **No architecture comparison was run.** The choice of SegFormer-B0 is a
   design rationale, not an empirical win.
9. **The application is not production-ready.** It is a research prototype with
   a demonstration UI.
10. **Some artifacts are hypothetical or incomplete.** D13.3/D13.4 were not
    launched; `final_b0_20261202` stopped after 3 of 5 epochs.

---

## 2. Scientific limitations

### 2.1 The preprocessing question

The project's stated research question is:

> To what extent does astronomy-aware preprocessing improve SegFormer-B0
> segmentation of faint galaxy structures?

The reported run uses E0 (percentile normalisation). E1 (background), E2
(asinh), E3 (CLAHE), and E4 (all) are implemented but were not trained and
evaluated in a controlled comparison.

**What would be needed:**

- train identical models under E0, E1, E2, and E4,
- use the same split, seed, architecture, loss, and schedule,
- select on validation macro Dice,
- evaluate each selected checkpoint once on the test set,
- report per-class and macro metrics with confidence intervals,
- ideally repeat across multiple seeds.

Until then, the honest statement is: "E0 is implemented and justified, but its
benefit relative to other profiles is not established."

### 2.2 Convergence

D9.1 validation macro Dice by epoch:

```text
0.37815 -> 0.34852 -> 0.48420 -> 0.56991 -> 0.58722
```

The best value is at epoch 5. The curve had not clearly plateaued. Five epochs
is short for fine-tuning a transformer on a new domain.

**What would be needed:**

- a longer schedule with early stopping,
- learning-rate and batch-size sensitivity analysis,
- training/validation loss curves over more epochs,
- a compute budget appropriate to the task.

### 2.3 Single seed and single split

All reported results come from seed 42 and one frozen split. There is no
multi-seed run, no cross-validation, and no confidence interval.

**What would be needed:**

- at least 3 to 5 seeds per configuration,
- mean and standard deviation for macro Dice and per-class Dice,
- a paired comparison across seeds for any claimed improvement.

A difference of a few percentage points between runs cannot be interpreted
without this variance estimate.

### 2.4 Small test set and low support

The test set has 432 samples and 3,283,687 effective pixels, but the class
distribution is extremely skewed:

| Class | Test support |
|---|---:|
| Core | 3,679 |
| Bar | 706,693 |
| Arms | 2,569,669 |
| Star | 3,646 |

Core and star metrics are based on only a few thousand pixels. A handful of
images can move their Dice substantially. Their metrics should be reported with
support counts and treated as uncertain.

### 2.5 No external validation

The test set comes from the same benchmark distribution as training. There is no
external dataset from a different telescope, survey, or processing pipeline.
Therefore the results do not establish generalisation beyond this benchmark.

**What would be needed:**

- an external FITS dataset with comparable labels,
- a documented domain shift,
- evaluation without retraining, and optionally with fine-tuning,
- per-class and calibration analysis.

### 2.6 No architecture comparison

The report compares SegFormer runs, not architectures. There is no U-Net,
DeepLabV3+, or Mask2Former baseline trained on the same split with the same
protocol.

**What would be needed:**

- identical data, preprocessing, loss, and selection protocol,
- comparable parameter budgets or clearly reported differences,
- multiple seeds,
- a statistical comparison.

Without this, the correct statement is: "SegFormer-B0 was chosen for its
hierarchical transformer design and lightweight decoder," not "SegFormer-B0 is
better."

### 2.7 Custom decoder

The decoder is inspired by SegFormer but is not the official decode head. This
means the model is not directly comparable to published SegFormer benchmark
numbers. It also means some design choices (resize to stage 1, fusion block,
dropout placement) are project-specific and untuned.

**What would be needed:**

- an ablation against the official decode head,
- a justification of the stage-1 fusion grid,
- a study of decoder width and dropout.

---

## 3. Data limitations

### 3.1 Band identity

`BAND_ORDER_IS_HEADER_VERIFIED = False`. The documented order `g, r, i, z, y` is
not proven from FITS headers. This limits physical interpretation:

- we cannot claim that a particular band drives a particular prediction,
- we cannot compare band importance to astrophysical expectations,
- we cannot guarantee that a new FITS file uses the same order.

**What would be needed:**

- header metadata with verified filter names,
- or an external calibration source,
- or a band-permutation sensitivity study.

### 3.2 Class imbalance

Training pixel shares:

```text
core: 0.12%
bar: 24.42%
arms: 75.35%
star: 0.12%
```

The model is dominated by arms. Class weighting and Dice help, but they do not
solve the problem. Bar recall remains 0.296.

**What would be needed:**

- a careful study of class weights and clipping ranges,
- boundary-aware losses,
- hard-example mining,
- patch sampling that oversamples rare structures,
- possibly a hierarchical or multi-task formulation.

### 3.3 Bar-arm ambiguity

The dominant error is bar-to-arms confusion. Possible causes include:

- genuine morphological overlap between bars and arms,
- annotation ambiguity in transition regions,
- class weighting that gives bar and arms the same weight,
- the model's bias toward the dominant arms class,
- limited spatial resolution.

These are hypotheses. No ablation isolates them.

**What would be needed:**

- a boundary-focused analysis,
- annotation consistency checks,
- a loss that explicitly models bar-arm boundaries,
- a class-weight ablation,
- higher-resolution or multi-scale features.

### 3.4 Ignore label and benchmark semantics

Raw 0 is ignore. This is correct for the benchmark, but it means the model is not
trained to predict "background." In deployment, a new image may contain
structures or artifacts not represented by the four classes. The model will
still assign one of the four classes to valid pixels.

**What would be needed:**

- an out-of-distribution or "other" class,
- calibrated confidence and abstention,
- a post-processing validity check.

### 3.5 No patch extraction

Each galaxy is one 208x208 sample. This is simple and preserves context, but it
limits the effective number of training samples and may underrepresent small
structures.

**What would be needed:**

- a patch-based dataset with overlap,
- a study of patch size and context,
- careful handling of masks at patch boundaries.

---

## 4. Modeling limitations

### 4.1 Short training

Five epochs, batch size 2, and a conservative learning rate are pilot settings.
The model is likely undertrained.

### 4.2 No hyperparameter search

Learning rate, weight decay, dropout, decoder width, and class weights were not
systematically tuned. The values are reasonable defaults, not optima.

### 4.3 No calibration

The model produces logits and softmax probabilities, but no calibration analysis
was performed. Probabilities should not be interpreted as calibrated
confidence.

**What would be needed:**

- reliability diagrams,
- expected calibration error,
- temperature scaling or another calibration method,
- per-class calibration analysis.

### 4.4 No uncertainty estimation

There is no ensembling, Monte Carlo dropout, or predictive uncertainty. A single
deterministic prediction is produced.

### 4.5 No post-processing

No morphological cleanup, connected-component filtering, or boundary refinement
is applied to the predicted mask. The raw argmax is used.

### 4.6 Loss variants untested

Focal and Tversky losses are implemented and unit-tested but not part of the
reported run. They may help rare classes, but the report does not claim they do.

---

## 5. Evaluation limitations

### 5.1 One test evaluation

D10 evaluated the test set once. This is good practice, but it means there is no
test-time variance estimate and no opportunity to detect a lucky or unlucky
split without new data.

### 5.2 Macro Dice with absent-class exclusion

The `exclude` policy is reasonable, but it means macro Dice depends on which
classes are present. If a rare class is absent from a batch or split, it does not
contribute. This is documented, but it complicates comparisons across splits.

### 5.3 No statistical tests

No confidence intervals, bootstrap intervals, or paired tests are reported.
Differences such as D9A 0.565 versus D9.1 0.587 should not be over-interpreted.

### 5.4 Descriptive D11 metrics

D11 computed per-sample metrics for visualisation selection. These are
descriptive and are not the official D10 global metrics. They must not be mixed
with D10 numbers.

---

## 6. Engineering limitations

### 6.1 Empty or placeholder modules

| File | Status |
|---|---|
| `src/evaluation/evaluate.py` | Empty (0 lines) |
| `src/inference/api.py` | Empty (0 lines) |
| `src/training/train.py` | Placeholder that raises `RuntimeError` |

The real evaluation and training entry points are experiment scripts. This is
acceptable for a research repository but confusing for a new user.

### 6.2 No CI pipeline

No continuous integration configuration was found. Tests are run manually. The
D11 report documents a successful full-suite run, but there is no automated
regression gate.

### 6.3 Backend metric inconsistency

`/api/model-info` per-class metrics differ from the authoritative D10 JSON in the
seventh decimal place. Macro metrics match. This should be fixed by loading the
JSON directly instead of duplicating values.

### 6.4 No packaging

The project runs from the repository root. There is no installable package,
versioned CLI, or dependency lock beyond `requirements.txt`.

### 6.5 No production hardening

The backend has good basic validation and path checks, but it is not a hardened
production service. There is no authentication, rate limiting, job queue,
persistent database, or horizontal scaling.

### 6.6 Frontend not usability-tested

The frontend builds and demonstrates the workflow, but no formal usability study
or accessibility audit was performed.

---

## 7. Threats to validity

| Threat | Type | Mitigation | Residual risk |
|---|---|---|---|
| Single seed | Internal validity | Fixed seed and documented config | No variance estimate |
| Single split | Internal validity | Frozen stratified split | Split-specific result |
| Short training | Construct validity | Pilot-scale claim | Undertrained model |
| Class imbalance | Construct validity | Weighted loss, macro Dice | Bar recall still low |
| Band order unverified | Construct validity | Documented caveat | Physical interpretation limited |
| Custom decoder | External validity | Clear labelling | Not benchmark-identical |
| No external data | External validity | None | Generalisation unproven |
| Test set reused by D11 descriptive analysis | Internal validity | D11 explicitly descriptive, no tuning | Minor optimism risk |
| D13.3/D13.4 hypothetical | Reporting validity | Explicitly flagged | Risk of accidental citation |
| Incomplete final run | Reporting validity | Flagged | Must not be reported as final |

---

## 8. What would be needed to make specific claims

| Claim | Evidence required |
|---|---|
| "Preprocessing improves segmentation" | Controlled E0 vs E1/E2/E4 training and evaluation, multiple seeds |
| "Class weighting caused the gain" | Single-variable ablation with the same epoch count and schedule |
| "SegFormer-B0 is better than U-Net" | Head-to-head architecture comparison on the same split |
| "The model generalises" | External dataset evaluation |
| "The model is calibrated" | Reliability diagrams and calibration metrics |
| "The model is production-ready" | Robustness, security, monitoring, and clinical/scientific validation |
| "Focal loss helps" | Controlled focal-vs-CE+Dice experiment |
| "Augmentation helps" | Controlled augmentation ablation |
| "Weighted sampling helps" | Multi-epoch sampling comparison with variance |
| "The final model is X" | A completed run with a summary and checkpoint, not an interrupted run |

---

## 9. Future work

The following roadmap is ordered by scientific value and feasibility.

### 9.1 Priority 1 — Answer the preprocessing question

Run a controlled ablation:

```text
E0: percentile normalisation
E1: background + normalisation
E2: asinh + normalisation
E4: background + asinh + normalisation + contrast
```

Keep architecture, split, seed, loss, and schedule fixed. Train each profile for
the same number of epochs with early stopping. Select on validation macro Dice.
Evaluate each selected checkpoint once on the test set. Repeat with at least
three seeds. Report mean and standard deviation per class.

This is the single most important experiment for the stated research question.

### 9.2 Priority 2 — Train longer and tune the schedule

- Extend training beyond 5 epochs with early stopping.
- Try learning rates around 3e-5, 6e-5, and 1e-4.
- Try batch sizes 2 and 4 if memory allows.
- Track validation macro Dice and per-class Dice over time.
- Report the epoch at which each class stabilises.

### 9.3 Priority 3 — Address bar-arm confusion

- Run a class-weight ablation, including no clipping and different clip ranges.
- Add boundary-aware losses or boundary supervision.
- Analyse bar-arm transition regions qualitatively.
- Try higher-resolution inputs or multi-scale fusion.
- Consider a post-processing step that enforces bar-arm consistency.

### 9.4 Priority 4 — Multi-seed evaluation

- Repeat the best configuration with at least 3 to 5 seeds.
- Report mean, standard deviation, and per-seed results.
- Use bootstrap confidence intervals for test metrics.
- Compare configurations with paired tests.

### 9.5 Priority 5 — Verify band identity

- Inspect FITS headers for filter metadata.
- If unavailable, run a band-permutation or band-ablation sensitivity study.
- Report which bands matter and whether the learned adapter is stable.
- Avoid physical claims until the order is verified.

### 9.6 Priority 6 — Compare architectures

- Train U-Net and DeepLabV3+ on the same split and protocol.
- Match parameter budgets or report them clearly.
- Compare per-class Dice, macro Dice, IoU, and inference cost.
- Use multiple seeds.

### 9.7 Priority 7 — Improve evaluation

- Add calibration analysis.
- Add uncertainty estimation (ensembling or MC dropout).
- Add boundary metrics (Boundary F1 or Hausdorff distance).
- Add per-sample error analysis with confidence intervals.
- Evaluate on an external dataset.

### 9.8 Priority 8 — Engineering hardening

- Implement `src/evaluation/evaluate.py` as a canonical evaluation CLI.
- Implement `src/training/train.py` as a canonical training CLI.
- Remove or implement `src/inference/api.py`.
- Add CI for tests and linting.
- Add packaging and versioned entry points.
- Fix the backend per-class metric duplication.
- Add authentication, rate limiting, and a job queue for deployment.
- Add a model registry and checkpoint versioning.

### 9.9 Priority 9 — Scientific extensions

- Add an "other" or out-of-distribution class.
- Explore multi-task learning with redshift or morphology labels if available.
- Explore self-supervised pretraining on unlabeled FITS images.
- Explore domain adaptation to other surveys.

---

## 10. What to say in a defense

A concise, honest limitations statement:

> "Our strongest verified result is 0.587 validation macro Dice and 0.606 test
> macro Dice from a five-epoch fine-tuning run. Arms segment well, but bar recall
> is only 0.296, and most bar errors are predicted as arms. The model is not
> converged, the evaluation is single-seed and single-split, and the
> preprocessing research question is not yet answered because only the E0 profile
> was trained. We also have an incomplete final run and two planning documents
> that were never launched, which we explicitly do not report as results. The
> engineering pipeline is complete and tested; the next step is a controlled
> preprocessing ablation with multiple seeds and a longer schedule."

This statement is strong because it is precise. It shows that the team knows
what the evidence supports and what it does not.
