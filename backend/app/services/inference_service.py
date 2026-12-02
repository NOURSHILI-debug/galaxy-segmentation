import csv, json, threading, uuid, shutil, time
from pathlib import Path
from typing import Any
import torch
from backend.app.config import ANALYSIS_DIR, DEFAULT_CHECKPOINT, ROOT
from src.inference.predict import predict_fits, load_inference_model

_model_lock = threading.Lock()
_cached: dict[str, Any] | None = None
_status: dict[str, dict[str, Any]] = {}


def get_model_info() -> dict[str, Any]:
    ckpt = torch.load(DEFAULT_CHECKPOINT, map_location='cpu', weights_only=False)
    cfg = ckpt.get('config', {})
    m = cfg.get('model', {})
    return {
        'architecture': m.get('name', 'segformer_b0'),
        'backbone': m.get('encoder_checkpoint', 'nvidia/mit-b0'),
        'input_channels': 5 if m.get('input_strategy') == 'five_channel_adapter' else 3,
        'output_classes': int(m.get('num_classes', 4)),
        'class_names': cfg.get('metrics', {}).get('class_names', ['Galaxy center or core','Galaxy bar','Galaxy arms','Star']),
        'checkpoint': str(DEFAULT_CHECKPOINT.relative_to(ROOT)),
        'input_resolution': '208x208 (native)',
        'adapter': str(m.get('adapter_spec', {}).get('type', 'FiveToThreeConvAdapter')),
        'checkpoint_epoch': ckpt.get('epoch'),
        'best_val_macro_dice': ckpt.get('best_val_macro_dice'),
    }


def _get_cached_model(device: str = 'auto'):
    global _cached
    with _model_lock:
        dev = torch.device('cuda' if device=='auto' and torch.cuda.is_available() else ('cpu' if device=='auto' else device))
        if _cached is not None and str(_cached['device']) == str(dev):
            return _cached
        model, ckpt, dev = load_inference_model(DEFAULT_CHECKPOINT, device=dev)
        _cached = {'model': model, 'ckpt': ckpt, 'device': dev}
        return _cached


def set_status(aid: str, **kwargs):
    _status.setdefault(aid, {}).update(kwargs)


def get_status(aid: str) -> dict[str, Any]:
    return _status.get(aid, {'status': 'unknown'})


def run_analysis(fits_path: Path, original_name: str, device: str = 'auto') -> dict[str, Any]:
    aid = uuid.uuid4().hex[:12]
    adir = ANALYSIS_DIR / aid
    adir.mkdir(parents=True, exist_ok=True)
    set_status(aid, status='running', stage='Validating FITS', analysis_id=aid)
    try:
        # copy input to isolated dir
        src_copy = adir / original_name
        shutil.copy2(fits_path, src_copy)
        set_status(aid, stage='Loading model')
        preloaded = _get_cached_model(device=device)
        set_status(aid, stage='Running segmentation')
        meta = predict_fits(src_copy, DEFAULT_CHECKPOINT, adir / 'outputs', device=str(preloaded['device']), preloaded=preloaded)
        set_status(aid, stage='Generating statistics')
        stats = _class_stats(meta)
        csv_path = adir / 'outputs' / meta['sample_id'] / 'class_statistics.csv'
        _write_stats_csv(stats, csv_path)
        meta['outputs']['class_statistics_csv'] = str(csv_path)
        meta['class_statistics'] = stats
        meta['analysis_id'] = aid
        meta['original_filename'] = original_name
        meta['status'] = 'completed'
        # save top-level result
        (adir / 'result.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        set_status(aid, status='completed', stage='Completed', result_path=str(adir/'result.json'))
        return meta
    except Exception as e:
        set_status(aid, status='failed', stage='Failed', error=str(e))
        (adir / 'error.json').write_text(json.dumps({'analysis_id':aid,'status':'failed','error':str(e)}), encoding='utf-8')
        raise


def _class_stats(meta: dict[str, Any]) -> dict[str, Any]:
    counts = meta.get('class_pixel_counts_valid_only', {})
    valid = meta.get('valid_pixels', 0) or 0
    rows = []
    for i, name in enumerate(meta.get('class_names', [])):
        c = int(counts.get(str(i), 0))
        pct = (c / valid * 100) if valid else 0.0
        rows.append({'class_id': i, 'class_name': name, 'pixel_count': c, 'percentage_valid_pixels': pct, 'present': c > 0})
    return {'valid_pixels': valid, 'invalid_pixels': meta.get('invalid_pixel_count', 0), 'rows': rows}


def _write_stats_csv(stats: dict[str, Any], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['class_id','class_name','pixel_count','percentage_valid_pixels','present'])
        w.writeheader(); w.writerows(stats['rows'])
