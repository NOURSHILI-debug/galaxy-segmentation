# Project Status and Next-Steps Audit

**Audit date:** 2026-12-02
**Repository:** `main` at `e7a759d96c6bc50673d1953e11339da8cdc22a7e`
**Scope:** Read-only investigation. No source, data, checkpoints, experiment artifacts, Git history, or reports were modified during this audit.

## A. Executive summary

The project has a verified scientific baseline and a usable SegFormer-B0 training pipeline. The dataset is 2,879 samples split without overlap into 2,015 train / 432 validation / 432 test samples. A clean 5-epoch D9.1 run produced a best validation macro Dice of **0.587218**, and the independent D10 test evaluation from epoch-5 `best.pt` produced a test macro Dice of **0.606334**.

The main unresolved research problem is that Bar segmentation remains weak and is heavily confused with Arms: D10 reports 495,055 ground-truth Bar pixels predicted as Arms, with Bar Dice 0.431649 and Bar recall 0.295599.

D13.2-D13.4 contain substantial implementation and experiment-framework work, but not controlled empirical optimization results. Loss, augmentation, and sampling implementations or configurations exist, yet only short smoke/pipeline-verification runs have actual D13 artifacts. The D13.4 reports also contain false/stale statements that no GPU is available; direct environment verification on 2026-12-02 found an accessible NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM and CUDA 12.6.

The most important next action is to verify and correct the focal/Tversky/combined-loss target-mask path, then run a small GPU baseline/smoke test before any candidate optimization.

## B. Project objective and experimental setup

**Scientific objective:** assess whether astronomy-aware preprocessing and controlled optimization improve SegFormer-B0 segmentation of four galaxy structures, especially faint Bar structures and the Bar-versus-Arms distinction. The research question is recorded in [README.md](../../../README.md).

**Dataset and classes:** the NASA Galaxy Segmentation FITS benchmark has five documented positional bands `g,r,i,z,y`, but the repository explicitly records that band identity is not FITS-header verified. Raw masks map raw 0 to ignored label 255 and raw 1-4 to Core, Bar, Arms, and Star IDs 0-3. The authoritative mapping is in [class_mapping.json](../../../dataset/metadata/class_mapping.json) and [mask_decoder.py](../../../src/data/mask_decoder.py).

**Frozen split:** original-sample-level, seed 42, class-presence-signature stratification, 2015/432/432 train/validation/test. The split integrity is recorded as OK in [split_summary.json](../../../dataset/metadata/split_summary.json).

**Preprocessing:** native 208x208 geometry and D3 E0 deterministic percentile-style default preprocessing are used by the baseline runs. Configuration and rationale are in [dataset.yaml](../../../configs/dataset.yaml) and [preprocessing.yaml](../../../configs/preprocessing.yaml).

**Model:** pretrained `nvidia/mit-b0` encoder plus a four-stage SegFormer-style MLP decoder and 4-channel prediction head. The implementation is in [segformer.py](../../../src/models/segformer.py). Baseline runs use a trainable 5-to-3 `FiveToThreeConvAdapter`, defined in [input_adapter.py](../../../src/models/input_adapter.py), because all five bands are preserved.

**Metrics:** macro Dice/IoU, pixel accuracy, macro precision/recall/F1, per-class Dice/IoU/precision/recall, and count-based 4x4 confusion matrices. Definitions and implementation: [metric_definitions.md](../../../docs/metric_definitions.md) and [metrics.py](../../../src/evaluation/metrics.py).

**Selection protocol:** validation macro Dice is the checkpoint-selection metric. The test set is evaluated once after validation selection and is not used for tuning. D9.1 asserts `test_split_accessed=false`; D10 explicitly recorded `test_split_accessed=true`, `tuning_performed=false`, in [test_metrics.json](d10_final_evaluation_20261124/test_metrics.json).

## C. Milestone status table

| Milestone | Status | What exists | What was actually executed | Evidence | Remaining work |
|---|---|---|---|---|---|
| D3 preprocessing | COMPLETED AND VERIFIED | E0/E1/E2/E4 configuration and preprocessing implementation/tests | Preprocessing and dataset integration used in D8-D10 baseline runs | [pipeline.py](../../../src/preprocessing/pipeline.py), [preprocessing.yaml](../../../configs/preprocessing.yaml), [test_preprocessing_pipeline.py](../../../tests/test_preprocessing_pipeline.py) | No post-D10 preprocessing optimization evidence |
| D4 dataset split | COMPLETED AND VERIFIED | Frozen train/val/test CSV files and integrity summary | 2879 samples split 2015/432/432 with no overlap | [split_summary.json](../../../dataset/metadata/split_summary.json) | Preserve as frozen |
| D8 pilot | COMPLETED AND VERIFIED | 2-epoch weighted? Actually unweighted CE+Dice 5-channel adapter run | 2 epochs completed; checkpoint and history exist | [pilot_summary.json](d8_pilot_5ch_adapter_20260523/pilot_summary.json), [experiment_meta.json](d8_pilot_5ch_adapter_20260523/experiment_meta.json) | Feasibility/pilot only |
| D9A weighted experiment | COMPLETED AND VERIFIED, WITH KNOWN RESUME LIMITATION | Weighted CE+Dice run and 5-epoch history/checkpoint | 5 epochs, but interrupted/resumed; DataLoader/RNG restoration caveat | [full/summary.json](d9_expA_weighted_ce_20260524/full/summary.json), [REPRODUCIBILITY_AUDIT.md](audit/REPRODUCIBILITY_AUDIT.md) | Use D9.1 as clean confirmation, not as an equivalently clean rerun |
| D9.1 baseline | COMPLETED AND VERIFIED | Clean 5-epoch run, best checkpoint, metadata, logs | 5 epochs uninterrupted; epoch 5 selected | [summary.json](d9_expA_confirmation_20261124/full/summary.json), [experiment_meta.json](d9_expA_confirmation_20261124/full/experiment_meta.json), [best.pt](d9_expA_confirmation_20261124/full/checkpoints/best.pt) | Historical baseline remains valid for validation comparison |
| D10 official evaluation | COMPLETED AND VERIFIED | Independent test script, config, test metrics | One test pass on 432 samples | [test_metrics.json](d10_final_evaluation_20261124/test_metrics.json), [run_d10_evaluation.py](d10_final_evaluation_20261124/run_d10_evaluation.py) | Do not rerun or tune against test |
| D11/D12 visualization/comparative analysis | COMPLETED AND VERIFIED AS ANALYSIS | Visualizations, inference demo, comparison figures and reports | D10 metrics summarized; synthetic/unseen inference run | [D11_REPORT.md](d11_visualization_inference_20261126/D11_REPORT.md), [D12_REPORT.md](d12_comparative_analysis_20261126/D12_REPORT.md) | Qualitative only, not new training evidence |
| D13.1 baseline audit | COMPLETED; SOME CLAIMS ARE NOW OUTDATED | Audit markdown and JSON | Read-only audit | [BASELINE_AUDIT.md](audit/BASELINE_AUDIT.md), [LOSS_AUDIT.md](audit/LOSS_AUDIT.md) | Reconcile with later focal/Tversky implementation |
| D13.2 loss implementation | PARTIALLY COMPLETED | Four loss types and configs | Unit tests cover CE/Dice/combined; dummy tests reported, but no evidence of a committed repository test for focal/Tversky | [losses.py](../../../src/training/losses.py), [test_losses.py](../../../tests/test_losses.py), [LOSS_EXPERIMENT_COMPARISON.json](LOSS_EXPERIMENT_COMPARISON.json) | Add real focal/Tversky tests and fix ignored-pixel handling |
| D13.3 augmentation/sampling | IMPLEMENTED, NOT EXPERIMENTALLY VERIFIED | Augmentation classes, configs, sampling framework docs | One 1-epoch no-augmentation verification artifact exists; no actual sampling run and no measured augmentation benefit | [augmentation.py](../../../src/preprocessing/augmentation.py), [D13_3_EXPERIMENT_COMPARISON.json](D13_3_EXPERIMENT_COMPARISON.json) | Sampling implementation and empirical augmentation comparisons missing |
| D13.4 experimental framework | INFRASTRUCTURE PREPARATION, NOT COMPLETED EMPIRICAL OPTIMIZATION | Loss/augmentation/sampling configs and reports | One 1-epoch 5/20-sample smoke run and one 1-epoch no-augmentation run; no 5-epoch Stage A-D runs or multi-seed runs | [D13_4_EXPERIMENTAL_RESULTS.md](d13_4/D13_4_EXPERIMENTAL_RESULTS.md), [smoke_ce_dice/summary.json](d13_4/smoke_ce_dice/summary.json), [no_aug/summary.json](augmentation_experiments/no_aug/summary.json) | Execute controlled GPU experiments after loss fixes |

## D. Verified baseline results

### D9.1 validation

Measured at epoch 5:

- Macro Dice: **0.5872183224**
- Macro IoU: **0.4425405229**
- Pixel accuracy: **0.807718** (epoch-5 summary)
- Core Dice: **0.539082132**
- Bar Dice: **0.394433546**
- Arms Dice: **0.886307478**
- Star Dice: **0.529050134**
- Bar recall: **0.260151847**

Source: [summary.json](d9_expA_confirmation_20261124/full/summary.json).

### D10 independent test

Measured once over 432 test samples:

- Pixel accuracy: **0.8313472021**
- Macro precision: **0.6428329698**
- Macro recall: **0.6649123096**
- Macro F1/Dice: **0.6063342834**
- Macro IoU: **0.4621523333**
- Effective pixels: 3,283,687

| Class | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| Core | 0.512678 | 0.344699 | 0.498587 | 0.527589 |
| Bar | 0.431649 | 0.275225 | 0.799720 | 0.295599 |
| Arms | 0.901585 | 0.820805 | 0.835455 | 0.979083 |
| Star | 0.579425 | 0.407881 | 0.437570 | 0.857378 |

Source: [test_metrics.json](d10_final_evaluation_20261124/test_metrics.json).

The test confusion matrix contains `495,055` ground-truth Bar pixels predicted as Arms. This is the clearest measured scientific failure mode and should not be called a general result beyond this frozen D10 test set.

## E. D13 implementation audit

### D13.1 baseline audit

The audit artifacts exist and support the split, checkpoint, and D10 findings. The [LOSS_AUDIT.md](audit/LOSS_AUDIT.md) claim that no focal/Tversky implementation exists is contradicted by the later implementation in [losses.py](../../../src/training/losses.py); it is a time-specific audit, not a current-state claim.

### D13.2 losses

Implemented:

- Weighted ignore-aware CE
- Multiclass soft Dice
- Focal loss
- Tversky loss
- Combined CE/Dice/Focal loss
- `SegmentationLossConfig` and loss factory

The focused test run passed 23 CE/Dice/config/D9 tests on 2026-12-02. The repository test suite's current `test_losses.py` and `test_d9_weighted_experiment.py` do not contain direct focal or Tversky regression tests. This contradicts the stronger wording in D13 reports claiming those losses were fully verified.

Potential bugs/risks:

1. Focal and Tversky receive targets containing 255 if used directly. Their one-hot construction is not robust to the ignore value and can fail or contribute invalid targets.
2. The clean-target workaround replacing 255 with 0 requires an independent valid/ignore mask. [losses.py](../../../src/training/losses.py) does have effective-mask logic, but this branch is currently not proven for focal/Tversky under raw 255 targets.
3. Focal `present_only=True` contains batch-0 assumptions and tensor/list handling that are more complex than the Dice implementation and need direct tests across batch sizes.
4. Tversky `present_only=False` includes absent classes and may be numerically valid but is not yet covered by repository tests.
5. Combined loss applies CE and Dice class weights and focal separately as implemented by the config, but the report's “applied exactly once” claim requires component-level tests.
6. All-invalid handling is tested for CE, but direct tests for Dice/Focal/Tversky and combined behavior are missing.

### D13.3 augmentation and sampling

The augmentation pipeline synchronizes image, mask, and validity-mask spatial transforms. Horizontal flip, vertical flip, and 90-degree rotation are implemented; categorical masks use nearest/explicit tensor rotations. Photometric jitter is image-only. But integration search found no augmentation wiring in the DataLoader/training engine and no sampling implementation in the current source tree. Thus augmentation and sampling have unit/integration evidence, but not empirical model improvement.

The D13.3 report's claim that bar is present in 60% of 50 inspected training samples is not a representative pixel-frequency claim and must not substitute for full-split analysis. The frozen full training split has 1,746/2,015 samples with Bar in [split_summary.json](../../../dataset/metadata/split_summary.json), i.e. 86.65%.

### D13.4 experiment framework

The D13.4 directory contains only:

- Configurations for loss, augmentation, and sampling candidates
- One 1-epoch `smoke_ce_dice` run
- One 1-epoch `no_aug` run on 20 training samples
- Reports and comparison JSON templates containing expected/hypothetical metrics

There is no 5-epoch Stage A-D result, no complete 60-run factorial, no multi-seed result, no run logs per candidate, and no candidate checkpoint set. Therefore D13.4 is infrastructure preparation, not empirical optimization.

The D13.4 document that says “no GPU available” is contradicted by current direct verification: PyTorch reports one RTX 3050 Laptop GPU, CUDA available, CUDA 12.6, 4096 MiB VRAM. It is also contradicted by D9.1/D10 historical hardware metadata, which records the same GPU.

## F. Experiment inventory

| Run | Seed | Epochs | Best/selected result | Checkpoint | Status |
|---|---:|---:|---|---|---|
| D8 pilot | 42 | 2 | Val macro Dice 0.390861 | [checkpoints/best.pt](d8_pilot_5ch_adapter_20260523/checkpoints/best.pt) | Measured pilot |
| D9A full | 42 | 5 | Val macro Dice 0.564972 at epoch 4 | [full/checkpoints/best.pt](d9_expA_weighted_ce_20260524/full/checkpoints/best.pt) | Measured, resume caveat |
| D9.1 confirmation | 42 | 5 | Val macro Dice 0.587218 at epoch 5 | [best.pt](d9_expA_confirmation_20261124/full/checkpoints/best.pt) | Measured clean confirmation |
| D10 test | n/a | n/a | Test macro Dice 0.606334 | Same D9.1 checkpoint | Measured independent test |
| D11 inference | n/a | n/a | Descriptive only | D9.1 checkpoint | Executed; synthetic/inference artifacts |
| D13.4 smoke CE/Dice | 42 | 1 | 20? Summary 5 train samples for smoke; val macro Dice 0.216243 | [smoke_ce_dice/best.pt](d13_4/smoke_ce_dice/best.pt) | CPU/pipeline smoke, not comparable |
| D13 no_aug | 42 | 1 | 20 training samples, val macro Dice 0.206423 | [no_aug/best.pt](augmentation_experiments/no_aug/best.pt) | Pipeline smoke, not full training |
| D13 loss candidates | 42 | 0 | No measured run | Config-only | Not executed |
| D13 augmentation candidates | 42 | 0 | No measured run | Config-only | Not executed |
| D13 sampling candidates | 42 | 0 | No measured run | Config-only | Not executed |
| D13 combination/multi-seed | 42/123/2026 | 0 | Missing | Missing | Planned only |

## G. Blockers and risks

**Severity 1 – Blocking: target-mask correctness for focal/Tversky/combined.** The loss implementations and D13 reports are inconsistent about 255 handling. No experiment should start until raw 255 targets, valid-mask semantics, and clean-target conversion are proven with tests and one GPU batch.

**Severity 1 – Blocker for fair optimization: augmentation/sampling integration.** Their classes/configs exist, but there is no evidence they are wired into training dataloaders or engines.

**Severity 1 – Data leakage/test isolation.** The D10 test and D9.1 official checkpoint are complete and trustworthy. Do not permit test labels or test metrics to guide future model selection. [D10 test_metrics.json](d10_final_evaluation_20261124/test_metrics.json) must remain frozen.

**Severity 2 – Resume/reproducibility.** Checkpoints do not store Python/NumPy/Torch/CUDA RNG state or DataLoader sampler state. D9A is therefore not an exact resume reconstruction.

**Severity 2 – Single seed.** D9.1 and D10 are single-seed evidence. No multi-seed confidence interval or seed variance exists.

**Severity 2 – Test-set-dependent documentation.** D13 reports repeatedly treat expected/hypothetical ranges as if they were expected measurements. They must be labeled “hypothesis,” not “result.”

**Severity 2 – Fair comparison risk.** Stage A, B, C designs must keep model, preprocessing, seed, split, optimizer, epochs, checkpoint selection, and effective batch size fixed except for the one factor under test.

**Severity 3 – Band identity.** Five documented positional bands are used; FITS headers do not verify actual g/r/i/z/y identity.

**Severity 3 – Architecture scope.** No B1/B2/U-Net/DeepLab implementation exists. README and the model config freeze B0 only, so architecture comparisons are future work.

## H. Architecture readiness

| Architecture | Implementation | Pretrained encoder | Input adapter | Output | Training config | Readiness |
|---|---|---|---|---|---|---|
| SegFormer-B0 | Implemented and measured | `nvidia/mit-b0`, verified | 5->3 Conv2d available | 4 logits | Existing D9/D10 pipeline | READY for controlled optimization |
| SegFormer-B1 | No implementation | Not configured | None; 5->3 could be reused | Missing | Missing | NOT READY |
| SegFormer-B2 | No implementation | Not configured | None; 5->3 could be reused | Missing | Missing | NOT READY |
| U-Net | No implementation | N/A | 5-channel possible, but no contract | Missing | Missing | NOT READY |
| DeepLabV3+ | No implementation | Not configured | 5-channel adapter required | Missing | Missing | NOT READY |

B0 optimization should precede alternative architectures because B0 has a verified baseline, checkpoint, split protocol, and working training/evaluation pipeline. A B1/B2 comparison would otherwise have no scientifically comparable optimized reference.

## I. Recommended roadmap

1. **Priority 1 – Verify loss correctness and target-mask integration**
   - Files: [losses.py](../../../src/training/losses.py), [test_losses.py](../../../tests/test_losses.py), [engine.py](../../../src/training/engine.py)
   - Output: tests for raw 255, valid masks, all-invalid batches, batch >1, focal/Tversky/combined gradients and numerical stability
   - Blocker: currently missing/uncertain
   - GPU: 0–1 brief smoke

2. **Priority 2 – Reproduce D9.1 baseline under a controlled GPU protocol**
   - Files: D9.1 config/script, checkpoint, [training.py](../../../src/training/train.py)
   - Output: 5-epoch validation history and independent new checkpoint
   - Acceptance: macro Dice within a predeclared tolerance of 0.587218 if full setup matches historical configuration
   - GPU: required

3. **Priority 3 – Add and verify augmentation/sampling integration**
   - Files: [augmentation.py](../../../src/preprocessing/augmentation.py), [dataloader.py](../../../src/data/dataloader.py), [engine.py](../../../src/training/engine.py)
   - Output: training-only augmentation and training-only weighted/uniform sampling
   - GPU: required for 1-epoch pilot

4. **Priority 4 – Compare loss functions**
   - Candidates: CE+Dice baseline, focal+Dice, Tversky+CE, combined
   - Output: 5-epoch validation histories and per-class Bar/Arms metrics
   - GPU: required

5. **Priority 5 – Compare augmentation variants**
   - Use the winning validated loss
   - Output: no_aug, hflip, vflip, rotate90, combined
   - GPU: required

6. **Priority 6 – Compare sampling variants**
   - Use the winning loss and augmentation
   - Output: uniform, bar-presence, weighted sampling
   - GPU: required

7. **Priority 7 – Controlled combinations**
   - Test only the most promising loss+augmentation and loss+sampling pairs, then the full three-component combination
   - GPU: required

8. **Priority 8 – Multi-seed confirmation**
   - Repeat only the top 1-3 candidates with seeds 42, 123, and 2026
   - GPU: required

9. **Priority 9 – Freeze the optimized B0 candidate**
   - Output: selected checkpoint, full reproducible config, validation metrics, git/package/hardware metadata
   - GPU: no additional GPU time except final confirmation if needed

10. **Priority 10 – Architecture comparison**
   - Only after the optimized B0 candidate is frozen
   - GPU: required

11. **Priority 11 – One final independent test evaluation**
   - Use the selected validation-best model once on D10 test
   - No tuning after the test metrics are generated

## J. Immediate next action

Verify and correct focal/Tversky/combined loss handling of ignore label 255 and valid masks in read-only test code, then run a focused GPU smoke batch. This is first because D13.4's target pre-processing integration is explicitly incomplete and because no D13 loss experiment can be trusted until it produces finite gradients, correct ignore masking, and all-invalid handling.

## K. Questions requiring the researcher's decision

1. Should the final 5-channel adapter remain the experimental default, or should three-band selection become a separately justified ablation after band identity/header verification?
2. What minimum Bar Dice/recall improvement and maximum Arms/Core/Star degradation would be acceptable for selecting a D13 candidate?
3. Is a 5-epoch screen with seed 42 followed by 3-seed confirmation sufficient, or does the researcher require longer 20/50-epoch runs?
4. Should the Bar weight be explicitly de-clipped for D13, or should Bar improvements remain within the existing `[0.25,4.0]` weighting policy?
