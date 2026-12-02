# GALAXY LAB API Documentation

Base: `http://127.0.0.1:8000`

## GET /api/health
Returns backend/model/device status.
Response: `{status, model_available, checkpoint_available, devices[], app_version}`

## GET /api/model-info
Returns verified model/checkpoint metadata and frozen D10 official test reference. D10 values are historical and not computed from uploaded image.

## POST /api/analysis/validate
Multipart form: `file` (.fits/.fit)
Validates actual FITS content. Returns validation object with `valid, filename, size_bytes, dimensions, n_bands, dtype, header_summary, invalid_pixel_count, valid_pixel_count, min_value, max_value, errors[], warnings[]`.

## POST /api/analysis
Multipart form: `file`, `device` (`auto|cpu|cuda`).
Validates, runs real D9.1 inference via existing pipeline, stores outputs, returns analysis metadata/result.
Key result fields: `analysis_id, status, original_filename, sample_id, input_dimensions, n_bands, checkpoint_*, model_architecture, device, inference_runtime_seconds, total_pixels, valid_pixels, invalid_pixel_count, class_statistics, outputs`.

## GET /api/analysis/{analysis_id}
Returns stored result.json or status/error.

## GET /api/analysis/{analysis_id}/status
Returns current/recorded status.

## GET /api/analysis/{analysis_id}/files/{filename}
Downloads allowlisted output file. Allowed: `predicted_mask.png, overlay.png, original_display.png, four_panel.png, prediction.npy, class_probabilities.npy, metadata.json, class_statistics.csv`.
Rejects unknown filenames and path traversal.
