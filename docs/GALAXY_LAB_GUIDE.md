# GALAXY LAB Guide

## Overview
GALAXY LAB is a local research web app for running the frozen D9.1 SegFormer-B0 galaxy segmentation checkpoint on 5-band FITS inputs. It uses the existing `src/inference/predict.py` pipeline and does not retrain or modify model weights.

## Prerequisites
- Windows 11 / PowerShell
- Repo `.venv` with project dependencies
- Node.js/npm for frontend
- D9.1 checkpoint present: `experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt`

## Launch (Windows PowerShell)
Terminal 1 (backend):
```powershell
cd C:\Users\souro\Desktop\galaxy-segmentation
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2 (frontend):
```powershell
cd C:\Users\souro\Desktop\galaxy-segmentation\frontend
npm install
npm run dev
```

URLs:
- Frontend: http://localhost:5173
- Backend: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs

## Usage
1. Open New Analysis.
2. Upload a `.fits`/`.fit` file with 5 2D image HDUs/bands.
3. Review validation metadata. Display composite uses documented positional bands [1,2,3]; physical band identity is not FITS-header verified.
4. Select device (Auto/CPU/CUDA where available) and click RUN SEGMENTATION.
5. Explore Results: original, predicted mask, overlay; class toggles; opacity; zoom/pan; prediction statistics; downloads.

## Notes
- Official D10 metrics shown in app are frozen historical test results, not per-upload ground-truth evaluation.
- No arbitrary checkpoint upload or filesystem path exposure.
- Uploaded/analyzed files are stored locally under `backend/app/storage/analyses/`.
- Test split is never used as app test fixture.
- Inference builds the B0 architecture locally and restores all learned weights from the checkpoint, so running segmentation does not need to download the encoder from Hugging Face.

## D12.6 Visualization Fix
- Fixed frontend NPY parsing bug (int64 prediction.npy was misread as int32, causing vertical stripe artifacts). Backend prediction/PNG were correct.
- Unified class color mapping across app: Core red, Bar orange, Arms cyan, Star yellow, invalid/ignore dark neutral.
