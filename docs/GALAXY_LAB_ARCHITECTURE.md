# GALAXY LAB Architecture

## Components
- **Frontend**: React + TypeScript + Vite + Tailwind. Pages: Overview, New Analysis, Results Explorer, Model Information, About. Uses `/api` proxy in dev.
- **Backend**: FastAPI + Uvicorn. Validates FITS inputs, runs inference, stores per-analysis artifacts, serves allowlisted downloads.
- **Model/Inference**: Existing `src/inference/predict.py`, `src/visualization/galaxy_viz.py`, D3 preprocessing, SegFormer-B0 + FiveToThreeConvAdapter, frozen D9.1 checkpoint.

## Key endpoints
- `GET /api/health`
- `GET /api/model-info`
- `POST /api/analysis/validate`
- `POST /api/analysis`
- `GET /api/analysis/{id}`
- `GET /api/analysis/{id}/status`
- `GET /api/analysis/{id}/files/{filename}`

## Safety/Integrity
- Controlled checkpoint path: `experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt`
- No arbitrary checkpoint upload, no arbitrary filesystem exposure.
- Download allowlist and path resolution checks.
- FITS content validation before inference.
- No retraining/fine-tuning; D4/D8-D12 artifacts preserved.
- D10 metrics displayed as frozen historical reference, separate from per-upload prediction stats.
