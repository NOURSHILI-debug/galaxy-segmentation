import argparse, json, os, platform, subprocess, sys, time
from pathlib import Path
import torch, yaml
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from torch.utils.data import DataLoader, Subset
from src.data.segmentation_dataset import GalaxySegmentationDataset, collate_galaxy_batch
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--epochs', type=int, default=5)
    args = ap.parse_args()

    out_dir = ROOT/'experiments/segformer/d9_expA_weighted_ce_20260524'
    smoke = args.smoke
    run_dir = out_dir / ('smoke' if smoke else 'full')
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT/'configs/training.yaml').read_text())
    cfg = json.loads(json.dumps(cfg))
    cfg['seed'] = 42
    cfg['epochs'] = 1 if smoke else args.epochs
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
    cfg['checkpoint_dir'] = str(run_dir/'checkpoints')
    cfg['model']['input_strategy'] = 'five_channel_adapter'
    cfg['model']['adapter_spec'] = {'type':'FiveToThreeConvAdapter','in_channels':5,'out_channels':3,'kernel_size':1,'bias':True,'init':'kaiming_uniform_weight_uniform_bias','trainable':True}
    cfg['model']['band_indices'] = None
    cfg['loss']['class_weights'] = list(WEIGHTS)
    cfg['loss']['ce_weight'] = 1.0
    cfg['loss']['dice_weight'] = 1.0
    # freeze other settings
    cfg['scheduler'] = {'name':'reduce_on_plateau','mode':'max','factor':0.5,'patience':2,'min_lr':1e-7}

    seed_everything(cfg['seed'])
    preproc = PreprocessingConfig()

    if smoke:
        train_ds = GalaxySegmentationDataset('train', repo_root=ROOT, preprocessing_config=preproc, band_indices=None)
        val_ds = GalaxySegmentationDataset('val', repo_root=ROOT, preprocessing_config=preproc, band_indices=None)
        train_loader = DataLoader(Subset(train_ds, list(range(16))), batch_size=2, shuffle=False, collate_fn=collate_galaxy_batch)
        val_loader = DataLoader(Subset(val_ds, list(range(8))), batch_size=2, shuffle=False, collate_fn=collate_galaxy_batch)
        # class weight provenance still from full training split, not subset
        full_train_loader = build_dataloader('train', batch_size=4, shuffle=False, num_workers=0, seed=42, preprocessing_config=preproc, band_indices=None, augmentation_strategy='no_aug')
    else:
        train_loader = build_dataloader('train', batch_size=cfg['batch_size'], shuffle=True, num_workers=0, pin_memory=False, seed=cfg['seed'], preprocessing_config=preproc, band_indices=None, augmentation_strategy='no_aug')
        val_loader = build_dataloader('val', batch_size=cfg['eval_batch_size'], shuffle=False, num_workers=0, pin_memory=False, seed=cfg['seed'], preprocessing_config=preproc, band_indices=None, augmentation_strategy='no_aug')
        full_train_loader = build_dataloader('train', batch_size=4, shuffle=False, num_workers=0, seed=42, preprocessing_config=preproc, band_indices=None, augmentation_strategy='no_aug')

    cw = compute_training_class_weights(full_train_loader, num_classes=4, ignore_index=255, device='cpu')
    assert cw['weights'] == WEIGHTS or all(abs(a-b)<1e-6 for a,b in zip(cw['weights'],WEIGHTS))

    model = build_model_from_config(cfg)
    engine = TrainingEngine(model=model, config=cfg, train_loader=train_loader, val_loader=val_loader)

    meta = {
        'experiment': 'd9_expA_weighted_ce',
        'smoke': smoke,
        'purpose': 'D9 Experiment A: enable training-only class weights in CE+Dice loss; controlled pilot, not final model.',
        'input_strategy': cfg['model']['input_strategy'],
        'adapter_spec': cfg['model']['adapter_spec'],
        'split_references': cfg['data']['splits'],
        'test_split_accessed': False,
        'seed': cfg['seed'],
        'epochs': cfg['epochs'],
        'batch_size': cfg['batch_size'],
        'optimizer': cfg['optimizer'],
        'lr': cfg['lr'],
        'weight_decay': cfg['weight_decay'],
        'grad_clip_norm': cfg['grad_clip_norm'],
        'amp': cfg['amp'],
        'loss': cfg['loss'],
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
    (run_dir/'experiment_meta.json').write_text(json.dumps(meta, indent=2))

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
    (run_dir/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'ok':True,'smoke':smoke,'elapsed_seconds':elapsed,'peak_gpu_mem_mb':peak_mem,'best_val_macro_dice':summary['best_val_macro_dice'],'best_epoch':summary['best_epoch'],'epochs_ran':summary['epochs_ran']}))

if __name__ == '__main__':
    main()