# Diagram Index

This folder contains the seven architecture and workflow diagrams used by the
technical report. Each file is a Markdown document with a single Mermaid
code block, so it renders directly on GitHub, GitLab, VS Code, and most
Markdown viewers with Mermaid support.

| File | Diagram | Primary report section |
|---|---|---|
| `01_full_project_architecture.md` | End-to-end project architecture | `01_PROJECT_OVERVIEW.md`, `09_COMPLETE_TECHNICAL_REFERENCE.md` |
| `02_dataset_construction.md` | Dataset audit, manifest, and split construction | `03_DATASET_AND_PREPROCESSING.md` |
| `03_image_mask_preprocessing.md` | Image/mask preprocessing and augmentation | `03_DATASET_AND_PREPROCESSING.md` |
| `04_segformer_b0_architecture.md` | SegFormer-B0 encoder/decoder tensor flow | `04_MODEL_ARCHITECTURE.md` |
| `05_finetuning_workflow.md` | Transfer-learning and fine-tuning workflow | `05_TRANSFER_LEARNING_AND_FINETUNING.md` |
| `06_evaluation_workflow.md` | Validation and official test evaluation workflow | `06_EXPERIMENTS_AND_RESULTS.md` |
| `07_inference_workflow.md` | Unseen-FITS inference workflow | `07_ENGINEERING_CONTRIBUTIONS.md`, `09_COMPLETE_TECHNICAL_REFERENCE.md` |

## Rendering notes

- The diagrams intentionally use conservative, code-verified component names.
- Dashed arrows mean "optional or not used in the reported run".
- The reported final run is D9.1 (checkpoint evaluated once by D10). D13.3 and
  D13.4 are labelled as not launched wherever they appear.
- Shape annotations are symbolic except where a concrete shape is stated as
  derived (for example, a 208x208 input produces a 52x52 stage-1 grid because
  the MiT-B0 stage-1 stride is 4).
