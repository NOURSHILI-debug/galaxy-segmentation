# D12.6 Debugging Report — Galaxy Lab Prediction Visualization

## Status
**COMPLETED** (root cause identified and fixed; backend prediction correct; frontend rendering corrected; tests/build green).

## 1. Original observed problem
After FITS upload/inference, Results Explorer showed correct Original composite but "Predicted Segmentation" and "Prediction Overlay" displayed repetitive thin vertical colored stripes.

## 2. Root cause
Frontend NPY parser in `frontend/src/pages/ResultsExplorer.tsx` misread int64 `prediction.npy` as int32. Because `predict_fits` saves prediction as `np.int64`, each class ID was decoded as `[value, 0]` 4-byte pairs, interleaving zeros and producing vertical stripes in canvas rendering. Backend `prediction.npy` and `predicted_mask.png` were correct.

## 3. Files responsible / changed
- `frontend/src/pages/ResultsExplorer.tsx` — fixed `parseNpy` to correctly parse i8/u8/i4/u4/i2/u2/i1/u1/f4 with correct byte widths; i8/u8 read via DataView BigInt64/BigUint64.
- `frontend/src/utils/constants.ts` — unified class/ignore color mapping.
- `frontend/src/pages/Overview.tsx` — updated class legend dots to same palette.
- `src/visualization/galaxy_viz.py` — unified class/ignore palette; added `interpolation='nearest'` for categorical panels in `plot_four_panel`.
- `tests/test_d11_inference_visualization.py` — updated ignore-color assertion to use `IGNORE_COLOR` (palette consistency change).
- `backend/tests/test_visualization_regression.py` — added regression tests.

## 4. Why bug happened
The parser had an i8 branch that used `new Int32Array(buf.slice(dataOffset))` (4-byte typed array) on 8-byte data. The intended i8 fallback was unreachable because the bad i8 branch returned early.

## 5. Fix
Parse NPY by dtype byte width; for i8/u8 read 8 bytes per element into Int32Array values (class IDs are small). Kept rendering pixel indexing as `(y*width+x)*4`-equivalent flat row-major `i*4`, which is correct because parsed data is row-major HxW.

## 6. Verification
- Backend stored `prediction.npy`: shape (208,208), int64, unique [0,1,2,3,255] — correct.
- Backend `predicted_mask.png`: (208,208,3), 5 unique colors — correct, no stripes.
- Node simulation of fixed parser on same NPY: correct counts and first-row values (no interleaved zeros).
- Frontend production build: success.
- Backend pytest: 13 passed.
- Full project suite: 461 passed, 2 skipped, 57 subtests passed.

## 7. Scientific integrity
- D9.1 checkpoint unchanged.
- D4 split unchanged.
- D10 not rerun; official D10 metrics unchanged (0.6063342833945118 / 0.462152333316027 / 0.8313472020932567 / 432).
- No training or test-set tuning performed.

## 8. Remaining limitations
- No automated browser screenshot capture in this environment; verification used backend artifacts + Node parse simulation + build/tests.
- Existing full worktree remains dirty from prior milestones (preserved).
- D13 still pending (final documentation/packaging).
