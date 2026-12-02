# D12.5 Test Report

## Backend automated tests (pytest)
Command:
```powershell
$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -m pytest backend/tests/test_api.py -q
```
Result: **9 passed in 14.93s**

Covered:
- `/api/health`
- `/api/model-info` (includes D10 reference fields)
- valid FITS validation
- wrong band count rejection
- all-NaN rejection
- non-FITS extension rejection
- path traversal rejection
- CPU end-to-end analysis on synthetic 5-band FITS (not D4 test split): outputs, stats rows, valid-pixel percentage sum, downloads, disallowed file rejection
- invalid analysis download 404

## End-to-end smoke test (TestClient, synthetic FITS)
Command:
```powershell
$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe C:\Users\souro\AppData\Local\Temp\opencode\galaxy_lab_smoke.py
```
Observed:
- validate: 200, valid=true, 5 bands, 208x208, 43264 valid pixels
- analyze (cpu): 200, status=completed, runtime ~0.097s, outputs include predicted_mask.png/overlay.png/original_display.png/four_panel.png/prediction.npy/class_probabilities.npy/metadata.json/class_statistics.csv
- downloads: mask_png 200, meta_json 200, csv 200

## Frontend build
Command:
```powershell
cd frontend; npm run build
```
Result: **built successfully** (Vite production build; chunk size warning only).

## Not run / limitations
- No browser-automated UI screenshot capture in this run.
- No dedicated frontend unit/e2e test suite added (time/scope). Manual/e2e smoke through API and successful build verified.
- Existing full 450-test suite not fully rerun in D12.5; prior recorded baseline after D11: 448 passed, 2 skipped, 0 failed.
