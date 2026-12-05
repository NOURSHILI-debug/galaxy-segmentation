import json, io, os
from pathlib import Path
import numpy as np
import pytest
from astropy.io import fits
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.config import DEFAULT_CHECKPOINT

client = TestClient(app)

def make_synth_fits(path: Path, bands=5, h=208, w=208, bad=False):
    rng = np.random.default_rng(42)
    arr = rng.normal(0, 1, size=(bands, h, w)).astype(np.float32)
    if bad:
        arr[:] = np.nan
    hdus = [fits.PrimaryHDU(data=arr[0])] + [fits.ImageHDU(data=arr[i]) for i in range(1,bands)]
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path

def test_health():
    r = client.get('/api/health')
    assert r.status_code == 200
    d = r.json()
    assert d['status'] == 'ok'
    assert 'devices' in d
    assert d['checkpoint_available'] == DEFAULT_CHECKPOINT.exists()

def test_model_info():
    r = client.get('/api/model-info')
    assert r.status_code == 200
    d = r.json()
    assert d['architecture'] == 'segformer_b0'
    assert d['input_channels'] == 5
    assert d['output_classes'] == 4
    assert 'd10_official_test' in d
    assert d['d10_official_test']['n_samples'] == 432

def test_validate_valid_fits(tmp_path):
    p = make_synth_fits(tmp_path/'ok.fits')
    with p.open('rb') as f:
        r = client.post('/api/analysis/validate', files={'file': ('ok.fits', f, 'application/fits')})
    assert r.status_code == 200
    d = r.json()
    assert d['valid'] is True
    assert d['n_bands'] == 5
    assert d['dimensions'] == [208,208]

def test_validate_wrong_band_count(tmp_path):
    p = make_synth_fits(tmp_path/'bad.fits', bands=3)
    with p.open('rb') as f:
        r = client.post('/api/analysis/validate', files={'file': ('bad.fits', f, 'application/fits')})
    d = r.json()
    assert d['valid'] is False
    assert any('5' in e for e in d['errors'])

def test_validate_all_nan(tmp_path):
    p = make_synth_fits(tmp_path/'nan.fits', bad=True)
    with p.open('rb') as f:
        r = client.post('/api/analysis/validate', files={'file': ('nan.fits', f, 'application/fits')})
    d = r.json()
    assert d['valid'] is False

def test_reject_non_fits_extension(tmp_path):
    p = tmp_path/'notfits.png'
    p.write_bytes(b'fake')
    with p.open('rb') as f:
        r = client.post('/api/analysis/validate', files={'file': ('notfits.png', f, 'image/png')})
    d = r.json()
    assert d['valid'] is False

def test_path_traversal_rejected():
    r = client.get('/api/analysis/abc123/files/../../secret.txt')
    assert r.status_code in (400, 404)

@pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(), reason='checkpoint missing')
def test_analysis_cpu_end_to_end(tmp_path, monkeypatch):
    from transformers import SegformerConfig, SegformerModel

    def fail_hub_lookup(*args, **kwargs):
        raise AssertionError("inference must not download the encoder from Hugging Face")

    monkeypatch.setattr(SegformerModel, "from_pretrained", fail_hub_lookup)
    monkeypatch.setattr(SegformerConfig, "from_pretrained", fail_hub_lookup)

    p = make_synth_fits(tmp_path/'synth.fits')
    with p.open('rb') as f:
        r = client.post('/api/analysis', files={'file': ('synth.fits', f, 'application/fits')}, data={'device':'cpu'})
    assert r.status_code == 200
    d = r.json()
    assert d['status'] == 'completed'
    assert d['input_dimensions'] == [208,208]
    assert d['num_classes'] == 4
    assert len(d['class_statistics']['rows']) == 4
    total_pct = sum(row['percentage_valid_pixels'] for row in d['class_statistics']['rows'])
    assert 99.0 <= total_pct <= 100.1
    # downloads
    for fn in ['predicted_mask.png','overlay.png','original_display.png','metadata.json','class_statistics.csv']:
        rr = client.get(f"/api/analysis/{d['analysis_id']}/files/{fn}")
        assert rr.status_code == 200
        assert len(rr.content) > 0
    # disallowed file
    rr = client.get(f"/api/analysis/{d['analysis_id']}/files/secret.txt")
    assert rr.status_code == 400

def test_download_invalid_analysis():
    r = client.get('/api/analysis/doesnotexist/files/predicted_mask.png')
    assert r.status_code == 404
