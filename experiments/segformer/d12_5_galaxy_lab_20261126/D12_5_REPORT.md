# D12.5 Report — GALAXY LAB

## Status
**COMPLETED (local functional MVP)** — backend + frontend implemented, real D9.1 inference wired through existing `src/inference/predict.py`, synthetic FITS end-to-end workflow verified, backend tests passed. No retraining, no D10 rerun, no checkpoint/split/config changes.

## What was built
- **Backend (FastAPI)**: `backend/app/main.py`, routes for health/model-info/validate/analysis/status/file download, services for FITS validation, inference execution, class statistics, safe file allowlist downloads.
- **Frontend (React + TypeScript + Vite + Tailwind)**: Overview, New Analysis, Results Explorer, Model Information, About pages; real API integration; upload/validation; device selection; truthful stage indicator; 3-panel visualization (original/prediction/overlay) with zoom/pan, overlay opacity, class visibility toggles; prediction statistics charts; export buttons.
- **Integration**: uses existing `src/inference/predict.py` and frozen checkpoint `experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt`. Added backward-compatible `preloaded` arg to `predict_fits` for model reuse.

## Working features
- Real 5-band FITS upload and backend content validation (.fits/.fit, 5 2D HDUs, shape consistency, finite pixels).
- Real inference via D9.1 checkpoint; outputs: predicted_mask.png, overlay.png, original_display.png, four_panel.png, prediction.npy, class_probabilities.npy, metadata.json, class_statistics.csv.
- Real prediction statistics from actual prediction arrays (valid-pixel counts/percentages).
- Official D10 metrics displayed separately as frozen historical evaluation.
- Safe downloads via filename allowlist and analysis ID path checks.
- CUDA/CPU device selection (auto/cpu/cuda).

## Limitations / partials
- Frontend class toggles/overlay are rendered client-side from `prediction.npy` + original display; they are faithful to prediction but not a server-side re-render.
- No persistent database/history UI; analysis artifacts stored under `backend/app/storage/analyses/{id}/`.
- No PDF report generation; CSV/JSON/PNG/NPY exports provided.
- No GT upload/evaluation workflow in UI (backend/metrics infrastructure exists in repo; not exposed in D12.5 UI).
- Frontend automated tests were not added due time/scope; build passes and e2e smoke test passed.
- Browser screenshots not captured automatically in this run; smoke test logs provide execution evidence.

## Preservation
No retraining/fine-tuning/checkpoint changes. D4 splits, D8/D9A/D9.1/D10/D11/D12 artifacts preserved. D10 not rerun. No git staging/commit/push/reset/clean/stash/amend.
