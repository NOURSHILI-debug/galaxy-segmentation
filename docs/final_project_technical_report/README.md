# Galaxy Structure Segmentation — Technical Report

**Authors:** Nour Shili and Sourour Jaouadi
**Project:** Five-band galaxy structure segmentation with SegFormer-B0
**Report date:** December 2026

This folder is a self-contained technical knowledge base for the project. It is
written from verified source code and experiment artifacts. It distinguishes
what was implemented, tested, trained, evaluated, and what remains
hypothetical or incomplete.

---

## Documents

| # | Document | Focus |
|---|---|---|
| 01 | [`01_PROJECT_OVERVIEW.md`](01_PROJECT_OVERVIEW.md) | Executive summary, research question, results at a glance |
| 02 | [`02_COMPUTER_VISION_FOUNDATIONS.md`](02_COMPUTER_VISION_FOUNDATIONS.md) | Segmentation, FITS, transformers, losses, metrics |
| 03 | [`03_DATASET_AND_PREPROCESSING.md`](03_DATASET_AND_PREPROCESSING.md) | Audit, manifest, splits, E0-E4, augmentation |
| 04 | [`04_MODEL_ARCHITECTURE.md`](04_MODEL_ARCHITECTURE.md) | Adapter, MiT-B0, custom decoder, tensor shapes |
| 05 | [`05_TRANSFER_LEARNING_AND_FINETUNING.md`](05_TRANSFER_LEARNING_AND_FINETUNING.md) | Pretraining, hyperparameters, training engine |
| 06 | [`06_EXPERIMENTS_AND_RESULTS.md`](06_EXPERIMENTS_AND_RESULTS.md) | D8, D9A, D9.1, D10, D11, D12, D13, incomplete runs |
| 07 | [`07_ENGINEERING_CONTRIBUTIONS.md`](07_ENGINEERING_CONTRIBUTIONS.md) | Data, model, backend, frontend, tests |
| 08 | [`08_LIMITATIONS_AND_FUTURE_WORK.md`](08_LIMITATIONS_AND_FUTURE_WORK.md) | What is not proven and what to do next |
| 09 | [`09_COMPLETE_TECHNICAL_REFERENCE.md`](09_COMPLETE_TECHNICAL_REFERENCE.md) | File, config, command, metric, and API reference |
| 10 | [`10_PROFESSOR_DEFENSE_NOTES.md`](10_PROFESSOR_DEFENSE_NOTES.md) | Pitches, slide plan, demo script, 64 Q&A |

## Diagrams

| Figure | File |
|---|---|
| Full project architecture | [`diagrams/01_full_project_architecture.md`](diagrams/01_full_project_architecture.md) |
| Dataset construction | [`diagrams/02_dataset_construction.md`](diagrams/02_dataset_construction.md) |
| Image/mask preprocessing | [`diagrams/03_image_mask_preprocessing.md`](diagrams/03_image_mask_preprocessing.md) |
| SegFormer-B0 architecture | [`diagrams/04_segformer_b0_architecture.md`](diagrams/04_segformer_b0_architecture.md) |
| Fine-tuning workflow | [`diagrams/05_finetuning_workflow.md`](diagrams/05_finetuning_workflow.md) |
| Evaluation workflow | [`diagrams/06_evaluation_workflow.md`](diagrams/06_evaluation_workflow.md) |
| Inference workflow | [`diagrams/07_inference_workflow.md`](diagrams/07_inference_workflow.md) |

---

## The one-minute version

- **Data:** 2,879 matched five-band FITS samples, native 208x208, four classes
  plus ignore (raw 0 to 255), frozen split 2015/432/432, seed 42.
- **Model:** pretrained MiT-B0 encoder, learned 1x1 5-to-3 adapter, custom MLP
  decoder, raw logits at 208x208.
- **Training:** 5 epochs, AdamW, lr 6e-5, batch 2, class-weighted CE+Dice,
  validation macro Dice selection, no test access.
- **Best validation:** D9.1, macro Dice **0.5872183223848647** at epoch 5.
- **Official test:** D10, macro Dice **0.6063342833945118**, macro IoU
  **0.462152333316027**, pixel accuracy **0.8313472020932567**.
- **Per class:** arms Dice 0.902; bar Dice 0.432 with recall **0.296**; core
  Dice 0.513; star Dice 0.579.
- **Dominant error:** 495,055 bar pixels predicted as arms.
- **Main caveats:** only E0 preprocessing was used; five epochs is not
  converged; single seed and split; decoder is custom; band order is not
  header-verified; D13.3/D13.4 were not launched; `final_b0_20261202` is
  incomplete.

---

## Evidence rules used in this report

| Label | Meaning |
|---|---|
| Implemented | Exists in source code |
| Unit-tested | Exercised by a test module |
| Integration-tested | Multiple real components exercised together |
| Smoke-tested | Short end-to-end execution |
| Trained | Real optimisation produced a checkpoint |
| Evaluated | Metrics computed on a real held-out split |
| Hypothetical | Described but not produced |

Claims are traceable to file paths, functions, configs, or artifacts. Where
verification was impossible, the report says so.

---

## Do not present as results

- `experiments/segformer/d13_optimization_20261127/D13_3_EXPERIMENT_COMPARISON.json`
- `experiments/segformer/d13_optimization_20261127/d13_4/D13_4_VALIDATION_COMPARISON.json`
- `experiments/segformer/d13_optimization_20261127/d13_4/D13_4_FINAL_B0_SELECTION.md`
- `experiments/segformer/final_b0_20261202/` (interrupted after 3 of 5 epochs)

These are planning, hypothetical, or incomplete artifacts. The final verified
result is the D9.1 checkpoint evaluated once by D10.
