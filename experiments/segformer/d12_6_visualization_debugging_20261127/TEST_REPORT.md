# D12.6 Test Report

## Commands and results

1. Frontend parse simulation (Node)
- Command: `node C:\Users\souro\AppData\Local\Temp\opencode\test_parse_npy.mjs`
- Result: PASS — correct shape/counts, no interleaved zeros.

2. Frontend build
- Command: `cd frontend; npm run build`
- Result: PASS — Vite build succeeded (chunk-size warning only).

3. Backend tests
- Command: `$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -m pytest backend/tests -q`
- Result: **13 passed in 16.23s**

4. Targeted D11 visualization test (after ignore-color assertion update)
- Command: `$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -m pytest tests/test_d11_inference_visualization.py -q`
- Result: **4 passed in 26.73s**

5. Full project test suite
- Command: `$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -m pytest -q`
- Result: **461 passed, 2 skipped, 57 subtests passed in 67.68s**

## Notes
- Initial full-suite run before fixing D11 color assertion: 1 failed, 460 passed, 2 skipped (`test_four_panel_and_legend` expected old [0,0,0] ignore color; updated to `IGNORE_COLOR` after palette unification). Final rerun clean.
- D10 not rerun. Official metrics unchanged.
