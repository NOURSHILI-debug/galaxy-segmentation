# Root Cause Analysis — Galaxy Lab Vertical Stripe Artifact

## Observed problem
Results Explorer showed repetitive thin vertical colored stripes in "Predicted Segmentation" and "Prediction Overlay", while "Original display composite" looked correct.

## Data-flow trace
1. FITS upload/validation: `backend/app/services/file_validation.py` validates 5 2D HDUs, shape consistency, finite pixels.
2. Inference: `backend/app/services/inference_service.py` calls `src.inference.predict.predict_fits`.
3. Preprocessing/model input: `predict_fits` loads FITS via `load_image_fits`, applies `preprocess_image`, builds `[1,5,H,W]` tensor.
4. Forward/logits: `logits = model(x)` -> `[1,4,H,W]`, `probs = softmax(logits, dim=1)`, `pred = argmax(dim=1)` -> `[H,W]`.
5. Serialization: `prediction.npy` saved as `int64` `[H,W]`; `predicted_mask.png` saved via `colorize_mask` + `plt.imsave`; `overlay.png` saved via `overlay_prediction` + `plt.imsave`.
6. Frontend: `ResultsExplorer.tsx` fetches `prediction.npy`, parses with `parseNpy`, renders on `<canvas>` via `ImageData` RGBA buffer.

## Evidence
Inspected stored analysis `backend/app/storage/analyses/dbe5ea2c1b12/outputs/1-49908/prediction.npy`:
- shape `(208,208)`, dtype `int64`, unique `[0,1,2,3,255]`, counts `{0:10,1:465,2:42343,3:211,255:235}` — **correct**.
- Backend `predicted_mask.png`: shape `(208,208,3)`, 5 unique colors — **correct, no stripes**.
- Simulated frontend parser bug on same NPY: first 20 decoded int32 values `[2,0,2,0,...]` with evens all `0` — **striped/corrupted**.

## Root cause
**Frontend NPY parser bug in `frontend/src/pages/ResultsExplorer.tsx`.**

`parseNpy` handled `descr.includes('i8')` by returning `new Int32Array(buf.slice(dataOffset))`. `Int32Array` interprets 4-byte elements, but NumPy int64 uses 8 bytes per value. For small class IDs in little-endian int64, each value becomes `[value, 0]` when read as two int32s. The canvas render loop read `w*h` elements from this interleaved buffer, so every other pixel became class 0, producing thin vertical stripes and shifting spatial layout.

Secondary issue: the i8 fallback code after this branch was unreachable.

## Why backend looked correct
Backend prediction/PNG generation used correct NumPy/PIL/matplotlib operations on the true `[H,W]` class array. The corruption occurred only in frontend NPY decoding.

## Fix
- Replaced `parseNpy` with correct dtype-aware parsing: handles u1/i1/i2/u2/i4/u4/f4/i8/u8, uses DataView for sized integer reads, reads int64/uint64 as 8-byte values via `getBigInt64/getBigUint64` and converts to Number.
- Updated class color mapping to be consistent across frontend and backend visualization (Core red, Bar orange, Arms cyan, Star yellow, invalid dark neutral) per debugging milestone.
- Added `interpolation='nearest'` for categorical mask panels in `plot_four_panel`.
- Added regression tests for mask colorization, PNG roundtrip, overlay alignment, NPY roundtrip, and fixed D11 legend/color test for new ignore color.
