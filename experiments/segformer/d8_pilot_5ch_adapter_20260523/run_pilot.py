import json, os, platform, subprocess, sys, time
from pathlib import Path
import torch, yaml
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.dataloader import build_dataloader
from src.preprocessing.pipeline import PreprocessingConfig
from src.training.engine import TrainingEngine, build_model_from_config, compute_training_class_weights
from src.training.reproducibility import seed_everything

def git(cmd):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        return r.stdout.strip()
    except Exception as e:
        return str(e)

def main():
    cfg_path = ROOT/'configs/training.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg = json.loads(json.dumps(cfg))
    # controlled pilot bounds
    cfg['epochs'] = 2
    cfg['batch_size'] = 2
    cfg['eval_batch_size'] = 2
    cfg['patience'] = 2
    cfg['amp'] = False
    cfg['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg['checkpoint_dir'] = str(ROOT/'experiments/segformer/d8_pilot_5ch_adapter_20260523/checkpoints')
    out_dir = ROOT/'experiments/segformer/d8_pilot_5ch_adapter_20260523'
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.get('seed',42))

    preproc = PreprocessingConfig()
    # train/val only - DO NOT instantiate test
    train_loader = build_dataloader('train', batch_size=cfg['batch_size'], shuffle=True, num_workers=0, pin_memory=False, seed=cfg['seed'], preprocessing_config=preproc, band_indices=None, augmentation_strategy='no_aug', augmentation_seed=cfg['seed'], sampling_strategy='uniform', sampling_seed=cfg['seed'])
    val_loader = build_dataloader('val', batch_size=cfg['eval_batch_size'], shuffle=False, num_workers=0, pin_memory=False, seed=cfg['seed'], preprocessing_config=preproc, band_indices=None, augmentation_strategy='no_aug', augmentation_seed=cfg['seed'], sampling_strategy='uniform')

    # training-only class weights provenance (not enabling weighted loss by default)
    cw = compute_training_class_weights(train_loader, num_classes=4, ignore_index=255, device='cpu')
    (out_dir/'training_class_weights.json').write_text(json.dumps(cw, indent=2))

    model = build_model_from_config(cfg)
    engine = TrainingEngine(model=model, config=cfg, train_loader=train_loader, val_loader=val_loader)

    meta = {
        'experiment': 'd8_pilot_5ch_adapter_20260523',
        'purpose': 'Controlled D8 pilot to validate end-to-end training path and hardware feasibility; not hyperparameter tuning or performance claim.',
        'input_strategy': cfg['model']['input_strategy'],
        'adapter_spec': cfg['model']['adapter_spec'],
        'band_indices': cfg['model']['band_indices'],
        'documented_band_order': cfg['model']['documented_band_order'],
        'band_order_header_verified': cfg['model'].get('band_order_header_verified', False),
        'split_references': cfg['data']['splits'],
        'test_split_accessed': False,
        'preprocessing': preproc.to_dict() if hasattr(preproc,'to_dict') else {'name':'E0','note':'default PreprocessingConfig'},
        'seed': cfg['seed'],
        'deterministic': cfg.get('reproducibility',{}).get('deterministic', False),
        'model': {k: cfg['model'].get(k) for k in ['name','encoder_checkpoint','pretrained','num_classes','ignore_index','input_strategy']},
        'optimizer': cfg.get('optimizer'),
        'scheduler': cfg.get('scheduler'),
        'loss': cfg.get('loss'),
        'metrics': cfg.get('metrics'),
        'epochs': cfg['epochs'],
        'batch_size': cfg['batch_size'],
        'eval_batch_size': cfg['eval_batch_size'],
        'amp': cfg['amp'],
        'device': cfg['device'],
        'class_weights_provenance': cw,
        'class_weights_enabled': cfg.get('loss',{}).get('class_weights') is not None,
        'hardware': {
            'platform': platform.platform(),
            'python': sys.version,
            'torch': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'gpu_mem_gb': round(torch.cuda.get_device_properties(0).total_memory/1024**3,2) if torch.cuda.is_available() else None,
        },
        'git': {
            'branch': git(['git','branch','--show-current']),
            'head': git(['git','rev-parse','HEAD']),
            'status_short_clean_at_run_start': None,
        },
    }
    (out_dir/'experiment_meta.json').write_text(json.dumps(meta, indent=2))

    t0=time.time()
    summary = engine.fit()
    elapsed=time.time()-t0
    summary['elapsed_seconds'] = elapsed
    summary['test_split_accessed'] = False
    summary['input_strategy'] = cfg['model']['input_strategy']
    summary['class_weights_provenance'] = cw
    (out_dir/'pilot_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'ok':True,'elapsed_seconds':elapsed,'best_val_macro_dice':summary['best_val_macro_dice'],'best_epoch':summary['best_epoch'],'epochs_ran':summary['epochs_ran']}))

if __name__ == '__main__':
    main()