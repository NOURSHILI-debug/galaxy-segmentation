import json, shutil, tempfile, uuid
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from backend.app.config import ALLOWED_DOWNLOADS, ANALYSIS_DIR, MAX_UPLOAD_BYTES
from backend.app.services.file_validation import validate_fits_file
from backend.app.services.inference_service import run_analysis, get_status

router = APIRouter()

def _safe_analysis_dir(analysis_id: str) -> Path:
    if not analysis_id or not all(c.isalnum() for c in analysis_id):
        raise HTTPException(status_code=400, detail="Invalid analysis id")
    p = (ANALYSIS_DIR / analysis_id).resolve()
    if ANALYSIS_DIR.resolve() not in p.parents and p != ANALYSIS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid analysis path")
    return p

@router.post("/api/analysis/validate")
async def validate(file: UploadFile = File(...)):
    name = file.filename or "upload.fits"
    suffix = Path(name).suffix or ".fits"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        size = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                tmp.close(); tmp_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"File too large. Limit {MAX_UPLOAD_BYTES} bytes.")
            tmp.write(chunk)
    try:
        result = validate_fits_file(tmp_path, name, size)
        return result
    finally:
        tmp_path.unlink(missing_ok=True)

@router.post("/api/analysis")
async def create_analysis(file: UploadFile = File(...), device: str = Form("auto")):
    if device not in {"auto", "cpu", "cuda"}:
        raise HTTPException(status_code=400, detail="device must be auto|cpu|cuda")
    name = file.filename or "upload.fits"
    suffix = Path(name).suffix or ".fits"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        size = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                tmp.close(); tmp_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"File too large. Limit {MAX_UPLOAD_BYTES} bytes.")
            tmp.write(chunk)
    try:
        validation = validate_fits_file(tmp_path, name, size)
        if not validation.get("valid"):
            raise HTTPException(status_code=400, detail={"message": "Invalid FITS input", "validation": validation})
        meta = run_analysis(tmp_path, name, device=device)
        return meta
    finally:
        tmp_path.unlink(missing_ok=True)

@router.get("/api/analysis/{analysis_id}")
def get_analysis(analysis_id: str):
    adir = _safe_analysis_dir(analysis_id)
    rp = adir / "result.json"
    ep = adir / "error.json"
    if rp.exists():
        return json.loads(rp.read_text(encoding="utf-8"))
    if ep.exists():
        return json.loads(ep.read_text(encoding="utf-8"))
    st = get_status(analysis_id)
    if st.get("status") != "unknown":
        return st
    raise HTTPException(status_code=404, detail="Analysis not found")

@router.get("/api/analysis/{analysis_id}/status")
def analysis_status(analysis_id: str):
    st = get_status(analysis_id)
    adir = _safe_analysis_dir(analysis_id)
    rp = adir / "result.json"
    if rp.exists():
        return {"analysis_id": analysis_id, "status": "completed", "stage": "Completed"}
    if (adir / "error.json").exists():
        err = json.loads((adir / "error.json").read_text(encoding="utf-8"))
        return {"analysis_id": analysis_id, "status": "failed", "stage": "Failed", "error": err.get("error")}
    if st.get("status") == "unknown":
        raise HTTPException(status_code=404, detail="Analysis not found")
    return {"analysis_id": analysis_id, **st}

@router.get("/api/analysis/{analysis_id}/files/{filename}")
def download_file(analysis_id: str, filename: str):
    if filename not in ALLOWED_DOWNLOADS:
        raise HTTPException(status_code=400, detail="File not allowed")
    adir = _safe_analysis_dir(analysis_id)
    rp = adir / "result.json"
    if not rp.exists():
        raise HTTPException(status_code=404, detail="Analysis not found")
    meta = json.loads(rp.read_text(encoding="utf-8"))
    # search in outputs
    sample_id = meta.get("sample_id")
    candidate = adir / "outputs" / sample_id / filename
    if not candidate.exists():
        # also check metadata outputs mapping
        outputs = meta.get("outputs", {})
        for v in outputs.values():
            if isinstance(v, str) and Path(v).name == filename:
                p = Path(v)
                if p.exists():
                    candidate = p
                    break
    if not candidate.exists():
        raise HTTPException(status_code=404, detail="File not found")
    resolved = candidate.resolve()
    if adir.resolve() not in resolved.parents:
        raise HTTPException(status_code=400, detail="Invalid file path")
    return FileResponse(str(resolved), filename=filename)
