from pathlib import Path
from typing import Any
import numpy as np
from astropy.io import fits
from backend.app.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES

def validate_fits_file(path: Path, original_name: str, size_bytes: int) -> dict[str, Any]:
    errors, warnings = [], []
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        errors.append(f"Unsupported extension '{ext}'. Allowed: .fits, .fit")
    if size_bytes > MAX_UPLOAD_BYTES:
        errors.append(f"File too large ({size_bytes} bytes). Limit is {MAX_UPLOAD_BYTES} bytes.")
    if errors:
        return {"valid": False, "filename": original_name, "size_bytes": size_bytes, "errors": errors, "warnings": warnings}

    try:
        with fits.open(path, memmap=False) as hdul:
            image_hdus = [h for h in hdul if h.data is not None and getattr(h.data, 'ndim', 0) == 2]
            if len(image_hdus) < 5:
                errors.append(f"Expected 5 2D image HDUs/bands; found {len(image_hdus)}.")
                return {"valid": False, "filename": original_name, "size_bytes": size_bytes, "errors": errors, "warnings": warnings}
            shapes = [tuple(h.data.shape) for h in image_hdus[:5]]
            if len(set(shapes)) != 1:
                errors.append(f"Band shapes mismatch: {shapes[:5]}")
            arr = np.stack([np.asarray(h.data, dtype=np.float32) for h in image_hdus[:5]], axis=0)
            finite = np.isfinite(arr)
            valid_pixels = int(np.all(finite, axis=0).sum())
            invalid_pixels = int(arr.shape[1]*arr.shape[2] - valid_pixels)
            if valid_pixels == 0:
                errors.append("No valid finite pixels found across 5 bands.")
            hdr = hdul[0].header
            header_summary = {}
            for k in ['SIMPLE','BITPIX','NAXIS','NAXIS1','NAXIS2','OBJECT','TELESCOP','INSTRUME','FILTER','BUNIT','DATE-OBS']:
                if k in hdr:
                    header_summary[k] = str(hdr[k])
            if len(header_summary) <= 4:
                warnings.append("Limited FITS header metadata available; band physical identities remain unverified.")
            warnings.append("Band display uses documented positional order [1,2,3] for visualization only; FITS-header verification is unavailable.")
            finite_vals = arr[finite]
            min_v = float(finite_vals.min()) if finite_vals.size else None
            max_v = float(finite_vals.max()) if finite_vals.size else None
            return {
                "valid": len(errors)==0,
                "filename": original_name,
                "size_bytes": size_bytes,
                "dimensions": [int(arr.shape[1]), int(arr.shape[2])],
                "n_bands": 5,
                "dtype": str(arr.dtype),
                "header_summary": header_summary,
                "invalid_pixel_count": invalid_pixels,
                "valid_pixel_count": valid_pixels,
                "min_value": min_v,
                "max_value": max_v,
                "errors": errors,
                "warnings": warnings,
            }
    except Exception as e:
        errors.append(f"FITS validation failed: {e}")
        return {"valid": False, "filename": original_name, "size_bytes": size_bytes, "errors": errors, "warnings": warnings}
