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

WEIGHTS = [1.0348117735499913, 0.25, 0.25, 1.0]

def git(cmd):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        return r.stdout.strip()
    except Exception as e:
        return str(e)

def main():
    out_dir = ROOT/'experiments/segformer/d9_expA_confirmation_20261124'/'full'
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT/'configs/training.yaml').read_text())
    cfg = json.loads(json.dumps(cfg))
    # Exact D9 ExpA configuration
    cfg['seed'] = 42
    cfg['augmentation'] = 'no_aug'
    cfg['sampling'] = {'strategy': 'uniform', 'strength': 1.0, 'seed': 42, 'per_class_weights': None}
    cfg['epochs'] = 5
    cfg['batch_size'] = 2
    cfg['eval_batch_size'] = 2
    cfg['lr'] = 6e-5
    cfg['weight_decay'] = 0.01
    cfg['grad_clip_norm'] = 1.0
    cfg['amp'] = False
    cfg['patience'] = 5
    cfg['min_delta'] = 0.0
    cfg['log_interval'] = 10
    cfg['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg['checkpoint_dir'] = str(out_dir/'checkpoints')
    cfg['model']['input_strategy'] = 'five_channel_adapter'
    cfg['model']['adapter_spec'] = {'type':'FiveToThreeConvAdapter','in_channels':5,'out_channels':3,'kernel_size':1,'bias':True,'init':'kaiming_uniform_weight_uniform_bias','trainable':True}
    cfg['model']['band_indices'] = None
    cfg['loss'] = {
        'num_classes': 4,
        'ignore_index': 255,
        'ce_weight': 1.0,
        'dice_weight': 1.0,
        'dice_smooth': 1e-6,
        'class_weights': list(WEIGHTS),
        'present_only': True,
        'all_invalid_loss': 'error',
    }
    cfg['metrics'] = {
        'num_classes': 4,
        'ignore_index': 255,
        'absent_class_policy': 'exclude',
        'class_names': ['Galaxy center or core','Galaxy bar','Galaxy arms','Star'],
    }
    cfg['scheduler'] = {'name':'reduce_on_plateau','mode':'max','factor':0.5,'patience':2,'min_lr':1e-7}
    cfg['optimizer'] = {'name':'adamw'}

    seed_everything(cfg['seed'])
    preproc = PreprocessingConfig()

    # Train/val only - test split never accessed
    train_loader = build_dataloader('train', batch_size=cfg['batch_size'], shuffle=True, num_workers=0, pin_memory=False, seed=cfg['seed'], preprocessing_config=preproc, band_indices=None, augmentation_strategy=cfg['augmentation'], augmentation_seed=cfg['seed'], sampling_strategy=cfg['sampling']['strategy'], sampling_seed=cfg['sampling']['seed'], bar_presence_strength=cfg['sampling']['strength'], per_class_sample_weights=cfg['sampling']['per_class_weights'])
    val_loader = build_dataloader('val', batch_size=cfg['eval_batch_size'], shuffle=False, num_workers=0, pin_memory=False, seed=cfg['seed'], preprocessing_config=preproc, band_indices=None, augmentation_strategy=cfg['augmentation'], augmentation_seed=cfg['seed'], sampling_strategy='uniform')
    full_train_loader = build_dataloader('train', batch_size=4, shuffle=False, num_workers=0, seed=42, preprocessing_config=preproc, band_indices=None)
    cw = compute_training_class_weights(full_train_loader, num_classes=4, ignore_index=255, device='cpu')
    assert all(abs(a-b)<1e-9 for a,b in zip(cw['weights'],WEIGHTS)), (cw['weights'], WEIGHTS)

    model = build_model_from_config(cfg)
    engine = TrainingEngine(model=model, config=cfg, train_loader=train_loader, val_loader=val_loader)

    meta = {
        'experiment': 'd9_expA_confirmation_20261124',
        'purpose': 'Uninterrupted confirmation of D9 ExpA weighted-loss SegFormer-B0 pilot. No hyperparameter changes.',
        'based_on': 'experiments/segformer/d9_expA_weighted_ce_20260524/full',
        'input_strategy': cfg['model']['input_strategy'],
        'adapter_spec': cfg['model']['adapter_spec'],
        'split_references': cfg['data']['splits'],
        'test_split_accessed': False,
        'seed': cfg['seed'],
        'epochs': cfg['epochs'],
        'batch_size': cfg['batch_size'],
        'eval_batch_size': cfg['eval_batch_size'],
        'optimizer': cfg['optimizer'],
        'lr': cfg['lr'],
        'weight_decay': cfg['weight_decay'],
        'grad_clip_norm': cfg['grad_clip_norm'],
        'amp': cfg['amp'],
        'loss': cfg['loss'],
        'metrics': cfg['metrics'],
        'scheduler': cfg['scheduler'],
        'class_weights_provenance': cw,
        'class_weights_enabled': True,
        'git': {'branch': git(['git','branch','--show-current']), 'head': git(['git','rev-parse','HEAD'])},
        'hardware': {
            'platform': platform.platform(), 'python': sys.version, 'torch': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'gpu_mem_gb': round(torch.cuda.get_device_properties(0).total_memory/1024**3,2) if torch.cuda.is_available() else None,
        },
    }
    (out_dir/'experiment_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    summary = engine.fit()
    elapsed = time.time()-t0
    peak_mem = torch.cuda.max_memory_allocated()/1024**2 if torch.cuda.is_available() else None
    summary['elapsed_seconds'] = elapsed
    summary['peak_gpu_mem_mb'] = peak_mem
    summary['test_split_accessed'] = False
    summary['class_weights_enabled'] = True
    summary['class_weights'] = WEIGHTS
    summary['class_weights_provenance'] = cw
    summary['interrupted'] = False
    summary['resumed'] = False
    (out_dir/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({'ok':True,'elapsed_seconds':elapsed,'peak_gpu_mem_mb':peak_mem,'best_val_macro_dice':summary['best_val_macro_dice'],'best_epoch':summary['best_epoch'],'epochs_ran':summary['epochs_ran']}))

if __name__ == '__main__':
    main()