# GALAXY LAB Architecture (D12.5)

## Overview
Local two-process app: FastAPI backend + React/Vite frontend. Backend owns validation, model execution, artifact storage, and safe downloads. Frontend owns UX, visualization controls, and charts.

## Backend
- `backend/app/main.py`: FastAPI app, CORS, routers.
- `backend/app/config.py`: controlled paths, checkpoint, upload limit, allowed downloads/origins.
- `backend/app/routes/health.py`: `/api/health`, `/api/model-info` (includes frozen D10 reference).
- `backend/app/routes/analysis.py`: `/api/analysis/validate`, `/api/analysis`, `/api/analysis/{id}`, `/api/analysis/{id}/status`, `/api/analysis/{id}/files/{filename}`.
- `backend/app/services/file_validation.py`: FITS content validation (extension, size, 5 2D HDUs, shape consistency, finite pixels, header summary).
- `backend/app/services/inference_service.py`: model cache/lock, runs `src.inference.predict.predict_fits` with `preloaded`, writes class_statistics.csv, stores result.json.

## Frontend
- `frontend/src/services/api.ts`: typed API client.
- `frontend/src/pages/*`: Overview, NewAnalysis, ResultsExplorer, ModelInformation, About.
- `frontend/src/pages/ResultsExplorer.tsx`: loads original image + prediction.npy, renders prediction/overlay on canvas, class toggles, opacity, zoom/pan, recharts statistics, download links.

## Data flow
1. User uploads FITS in New Analysis.
2. Backend validates actual FITS content.
3. Backend copies upload into isolated `backend/app/storage/analyses/{analysis_id}/`.
4. Backend loads/caches D9.1 checkpoint and calls existing `predict_fits`.
5. Existing pipeline applies D3 preprocessing, runs SegFormer-B0 + FiveToThreeConvAdapter, writes PNG/NPY/JSON outputs.
6. Backend computes prediction-only class statistics CSV and returns metadata.
7. Frontend renders images/stats/exports; no fake metrics.

## Security/controls
- Controlled checkpoint path (no arbitrary checkpoint upload).
- File size limit (`GALAXY_LAB_MAX_UPLOAD_BYTES`, default 50MB).
- FITS content validation before inference.
- Analysis ID alnum check + path resolution.
- Download filename allowlist.
- No shell execution based on uploaded filename.
- Local-only CORS origins for Vite dev.
