# D11 Inference Guide — Unseen 5-Band FITS Segmentation

## Purpose
Run 4-class galaxy segmentation on a **new 5-band FITS image** without a ground-truth mask using the selected D9.1 SegFormer-B0 checkpoint.

## Selected checkpoint
- `experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt`
- Architecture: SegFormer-B0 + pretrained MiT-B0 + `FiveToThreeConvAdapter` (5→3)
- Classes: 0 core, 1 bar, 2 arms, 3 star; ignore 255
- Validation macro Dice: 0.587218; Test macro Dice: 0.606334 (official D10, independent test set)

## Input requirements
- FITS file with 5 image HDUs/bands in documented positional order `(g,r,i,z,y)`.
- Band identity is **not FITS-header-verified**; loader uses positional order as in D1.
- 2D bands, same spatial shape; native expected 208×208 but model accepts shape compatible with preprocessing/model.
- NaN/invalid pixels are handled; invalid pixels are marked in `valid_mask` and excluded from filled training semantics.
- No ground-truth mask required.

## Exact command (PowerShell)
```powershell
$env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1';
.\.venv\Scripts\python.exe -m src.inference.predict `
  --input "path/to/new_galaxy.fits" `
  --checkpoint "experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt" `
  --output-dir "outputs/inference" `
  --device auto
```

## Python API
```python
from src.inference.predict import predict_fits
meta = predict_fits(
    fits_path='path/to/new_galaxy.fits',
    checkpoint_path='experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt',
    output_dir='outputs/inference',
    device='auto',  # or 'cpu'/'cuda'
)
```

## Outputs (`outputs/inference/<sample_id>/`)
- `original_display.png` — display composite (documented bands 1,2,3 as RGB-like visualization only; not header-verified physical RGB).
- `predicted_mask.png` — 4-class colored mask (ignore/invalid black).
- `overlay.png` — prediction overlay on display image.
- `four_panel.png` — original/GT(N/A)/prediction/overlay panel (GT absent for unseen inference).
- `prediction.npy` — `int64 [H,W]` class IDs 0-3, invalid/ignore as 255.
- `class_probabilities.npy` — `float32 [4,H,W]` softmax probabilities (not calibrated).
- `metadata.json` — input/checkpoint/model/device/runtime/invalid counts/class proportions/output paths/preprocessing digest.

## Troubleshooting
- **Missing checkpoint/file:** verify path; use repo-relative or absolute path.
- **Wrong band count:** five-channel adapter requires 5 bands. Loader error will report HDU/shape issues.
- **CUDA OOM:** use `--device cpu`.
- **NaNs:** preserved in loader validity mask; filled for model input per preprocessing contract; invalid pixels reported.
- **Different preprocessing:** inference defaults to `PreprocessingConfig()` (E0 default) as used in D8/D9.1; pass custom config only if intentionally reproducing another experiment.

## Limitations
- Not production-ready; single-checkpoint research prototype.
- Band order is documented positional, not FITS-header-verified.
- Softmax scores/proportions are not calibrated probabilities.
- No metrics are computed without ground truth.