# D11 Report — Qualitative Visualization, Error Analysis & Unseen FITS Inference

## 1. Objective
Complete D11.1–D11.4 for Galaxy Segmentation (SegFormer-B0/MiT-B0, 5-band FITS, 4 classes) without modifying/comprising completed D10 independent test evaluation.

## 2. Repository audit (Stage A)
- **Git:** `main` @ `e7a759d96c6bc50673d1953e11339da8cdc22a7e`; dirty worktree preserved (pre-existing D3–D10 changes untouched).
- **Key reusable modules:** `src/data/fits_loader.py`, `src/data/segmentation_dataset.py`, `src/data/dataloader.py`, `src/preprocessing/pipeline.py` (E0 default used in D8/D9.1), `src/models/segformer.py`, `src/models/input_adapter.py`, `src/training/checkpoint.py`, `src/training/engine.py` (`build_model_from_config`), `src/evaluation/metrics.py` (global CM, ignore/valid mask, absent-class exclude).
- **Artifacts inspected:** D4 splits (`dataset/metadata/train/val/test.csv`, `split_summary.json`), D10 `test_metrics.json`, D9.1 checkpoint/meta/summary.
- **Gaps identified:** `src/inference/predict.py` and `src/evaluation/evaluate.py` were empty; no `src/visualization` module; no D11 report/inference guide/tests.

## 3. Selected checkpoint (unchanged)
- `experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt`
- Epoch 5; val macro Dice 0.5872183223848647; D10 test macro Dice 0.6063342833945118; test macro IoU 0.462152333316027; test pixel acc 0.8313472020932567.
- Model: SegFormer-B0, `nvidia/mit-b0`, `FiveToThreeConvAdapter` 5→3, 4 classes, ignore 255, absent-class exclude.

## 4. D11.1 — Prediction visualization (COMPLETED)
- **Implementation:** `src/visualization/galaxy_viz.py`, `src/visualization/__init__.py`. Reusable 4-panel figure: original display composite, GT mask, prediction mask, overlay. Fixed class colors/legend; ignore/invalid shown distinctly; native 208×208 preserved; sample ID/metadata in titles.
- **Display note:** Original panel is a deterministic display composite from documented positional bands [1,2,3] (r,i,z in docs) for visualization only; band identity not FITS-header-verified.
- **Test-set visualizations:** Generated for selected frozen D4 test samples using the frozen D9.1 checkpoint and exact D3 preprocessing. D10 did **not** save per-sample predictions; D11 computed descriptive per-sample predictions for visualization selection only. **Official D10 global metrics unchanged; D10 not rerun.**
- **Outputs:** `experiments/segformer/d11_visualization_inference_20261126/visualizations/` including `class_legend.png`, `sample_grid.png`, `test_examples/`, `validation_examples/`, `confusion_matrix.png`, `per_class_dice_iou.png`, `per_class_precision_recall.png`.

## 5. D11.2 — Qualitative sample selection (COMPLETED)
- **Method:** Deterministic selection from descriptive per-sample metrics over frozen test (432) and val (432) splits. Selected strong/moderate/difficult by sample macro Dice; class-specific cases by per-class Dice/recall/FP (core low dice, bar low dice, arms low dice, star low recall, star high FP); plus 3 validation examples. No favorable-only selection; no model/tuning changes.
- **Manifest:** `experiments/segformer/d11_visualization_inference_20261126/selected_samples_manifest.json` (17 samples) with sample ID, paths, split, per-class Dice, sample macro Dice, selection reason.
- **Descriptive metrics:** `descriptive_test_per_sample_metrics.json` (clearly labeled as descriptive; official D10 metrics remain global CM-based in `test_metrics.json`).

## 6. D11.3 — Error analysis (COMPLETED)
- **Official aggregate reference:** D10 global confusion matrix and per-class metrics (`experiments/segformer/d10_final_evaluation_20261124/test_metrics.json`).
- **Charts:** `confusion_matrix.png`, `per_class_dice_iou.png`, `per_class_precision_recall.png`.
- **Table:** `error_analysis_table.json`.

| Observed problem | Class | Evidence (D10 official) | Possible explanation (hypothesis) | Limitation |
|---|---|---|---|---|
| Bar low recall / missed bar regions | Bar (1) | Recall 0.296, Dice 0.432; GT bar→pred arms 495,055 of 706,693 | Bar-arm boundary ambiguity; elongated morphology; class weighting helped but bar remains hard | Single checkpoint/seed; descriptive examples only |
| Bar-arm confusion | Bar/Arms | GT bar→arms 495,055; GT arms→bar 50,528 | Adjacent/overlapping structures, annotation ambiguity | No causal ablation |
| Core confusion with bar | Core (0) | GT core→bar 1,714; recall 0.528; support 3,679 | Small core extent near bar; low support | Very low support, noisy |
| Star FP/missed | Star (3) | Precision 0.438, recall 0.857, support 3,646; FP from arms/background visible in CM | Compact bright sources resemble stars; arm/background false positives | Low support; precision limited |
| Arms overprediction into bar | Arms (2) | Dice 0.902 but GT bar→arms large; arms precision 0.835 | Dominant class; model favors arms in ambiguous bar regions | Class imbalance/annotation overlap |

**Principal findings:** D10 confirms strong arms segmentation but persistent bar recall deficit (~29.6%), core/star low-support uncertainty, and bar↔arms confusion as dominant error mode. Observations are separated from hypotheses; no causal claims.

## 7. D11.4 — Unseen FITS inference (COMPLETED)
- **Implementation:** `src/inference/predict.py` (`predict_fits`, `load_inference_model`, CLI main). Uses exact D1 FITS loading, D3 E0 preprocessing default, 5→3 adapter, SegFormer-B0, D9.1 checkpoint config, eval/no_grad, CPU/CUDA, NaN/invalid handling, no GT required, no weight updates.
- **Outputs per image:** original display PNG, predicted mask PNG, overlay PNG, 4-panel PNG, `prediction.npy`, `class_probabilities.npy`, `metadata.json`.
- **Demo:** Synthetic 5-band FITS (`demo_unseen_synthetic.fits`) created for pipeline demonstration only (not a real galaxy, not in D4 splits). Output: `experiments/segformer/d11_visualization_inference_20261126/outputs/inference/demo_unseen_synthetic/metadata.json`.
- **No suitable existing frontend found;** reliable CLI/Python pipeline provided as mandatory deliverable.

## 8. Exact inference command
```powershell
$env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1';
.\.venv\Scripts\python.exe -m src.inference.predict `
  --input "path/to/new_galaxy.fits" `
  --checkpoint "experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt" `
  --output-dir "outputs/inference" `
  --device auto
```

## 9. Example output files
- `outputs/inference/<sample_id>/original_display.png`
- `outputs/inference/<sample_id>/predicted_mask.png`
- `outputs/inference/<sample_id>/overlay.png`
- `outputs/inference/<sample_id>/four_panel.png`
- `outputs/inference/<sample_id>/prediction.npy`
- `outputs/inference/<sample_id>/class_probabilities.npy`
- `outputs/inference/<sample_id>/metadata.json`
- Demo: `experiments/segformer/d11_visualization_inference_20261126/outputs/inference/demo_unseen_synthetic/metadata.json`

## 10. Tests executed
| Command | Result |
|---|---|
| `.\.venv\Scripts\python.exe -m unittest tests.test_d11_inference_visualization -v` | **Ran 4 tests in 9.294s — OK** |
| `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` | **Ran 450 tests in 30.314s — OK (skipped=2), EXIT=0** |

D11 tests cover 4-panel/legend/ignore handling, predict_fits no-GT with synthetic FITS, invalid band count rejection, CLI missing-file validation. Full suite has no regressions.

## 11. Files created or modified
**Created:** `src/visualization/__init__.py`, `src/visualization/galaxy_viz.py`, `src/inference/__init__.py`, `tests/test_d11_inference_visualization.py`, `experiments/segformer/d11_visualization_inference_20261126/*` (report, guide, scripts, visualizations, manifests, charts, demo inference outputs, logs).
**Modified:** `src/inference/predict.py` (implemented from empty placeholder). 
**Not modified:** D8/D9/D9.1/D10 artifacts, selected checkpoint, D4 splits, D10 metrics.

## 12. Git status and preservation confirmation
- **Branch/HEAD:** `main` @ `e7a759d96c6bc50673d1953e11339da8cdc22a7e`.
- **Status:** pre-existing dirty D3–D10 worktree preserved; D11 added/modified only files listed above. No staging, commit, push, reset, clean, stash, or amend.
- **Confirmation:** D8/D9/D9.1/D10 artifacts and selected D9.1 checkpoint preserved; D10 not rerun; D4 splits unchanged; test split used only for descriptive qualitative visualization with frozen checkpoint, no tuning/model selection.

## 13. Limitations / blockers
- **D10 per-sample predictions not previously saved:** D11 computed descriptive per-sample metrics on frozen test split for visualization selection; clearly labeled as descriptive, not official D10 global metrics.
- **No real unseen raw FITS outside D4 splits in dataset/raw:** D11.4 demonstrated with a synthetic 5-band FITS; pipeline accepts real 5-band FITS as specified.
- **Star/core low support:** qualitative/per-class conclusions are noisy.
- **Display composite:** uses documented positional bands [1,2,3] for visualization only; band identity not FITS-header-verified.
- **Not production-ready:** single-checkpoint research prototype; softmax/proportions not calibrated.

## 14. Completion status
| Task | Status |
|---|---|
| D11.1 Prediction visualization | **COMPLETED** |
| D11.2 Qualitative sample selection | **COMPLETED** |
| D11.3 Error analysis | **COMPLETED** |
| D11.4 Unseen FITS inference | **COMPLETED** |