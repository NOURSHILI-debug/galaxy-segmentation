# Figure 7 — Unseen-FITS Inference Workflow

`src/inference/predict.py` accepts a 5-band FITS image without a mask, applies
the training preprocessing contract, runs the D9.1 checkpoint, and writes
visualisations plus arrays.

```mermaid
flowchart LR
  IN["Unseen FITS file<br/>imagedata_ID.fits"]
  VAL["validate file and HDU count<br/>exactly 5 data-bearing image HDUs"]
  LOAD["load_image_fits()<br/>[5, 208, 208] float32<br/>finite valid_mask"]
  PRE["E0 preprocessing<br/>0.5 / 99.5 percentile per band<br/>invalid fill 0.0"]
  ADP["FiveToThreeConvAdapter<br/>5 to 3"]
  MOD["SegFormer-B0 + D9.1 weights"]
  LOG["logits [1, 4, 208, 208]"]
  SM["softmax over classes"]
  ARG["argmax prediction [208, 208]"]
  IGN["mark invalid pixels as ignore 255"]
  OUT["outputs per sample"]
  O1["original_display.png"]
  O2["predicted_mask.png"]
  O3["overlay.png"]
  O4["four_panel.png"]
  O5["prediction.npy"]
  O6["class_probabilities.npy"]
  O7["metadata.json"]
  O8["class_statistics.csv<br/>added by backend service"]

  IN --> VAL --> LOAD --> PRE --> ADP --> MOD --> LOG --> SM --> ARG --> IGN --> OUT
  OUT --> O1
  OUT --> O2
  OUT --> O3
  OUT --> O4
  OUT --> O5
  OUT --> O6
  OUT --> O7
  OUT --> O8
```

## Inference contract

| Item | Value |
|---|---|
| Required input | One FITS file with exactly five 2D floating-point image HDUs |
| Ground-truth mask | Not required |
| Preprocessing | Same E0 defaults as training unless explicitly overridden |
| Spatial policy | Native size preserved; logits upsampled to input resolution |
| Model | Same adapter, MiT-B0 encoder, and decoder definition |
| Checkpoint | `experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt` |
| Device | `auto`, `cpu`, or `cuda` |
| Weight updates | None; `torch.no_grad()` and evaluation mode |
| Invalid pixels | Carried through the valid mask and marked ignore in outputs |
| Demo used in D11 | Synthetic 5-band FITS, clearly not a real galaxy |

## CLI

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe -m src.inference.predict `
  --input "path/to/new_galaxy.fits" `
  --checkpoint "experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt" `
  --output-dir "outputs/inference" `
  --device auto
```

## Application path

The FastAPI backend wraps `predict_fits` through
`backend/app/services/inference_service.py`, caches the loaded model, writes a
`result.json`, and exposes the results to the React frontend. The backend is a
convenience layer over the same inference function; it does not retrain or
alter the model.
