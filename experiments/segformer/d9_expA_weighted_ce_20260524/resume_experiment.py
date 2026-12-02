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
    out_dir = ROOT/'experiments/segformer/d9_expA_weighted_ce_20260524'/'full'
    ckpt_dir = out_dir/'checkpoints'
    last_ckpt = ckpt_dir/'last.pt'
    history_path = ckpt_dir/'history.jsonl'
    assert last_ckpt.exists(), last_ckpt
    assert history_path.exists(), history_path

    history = [json.loads(l) for l in history_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    completed_epochs = [int(r['epoch']) for r in history]
    last_epoch = max(completed_epochs)
    target_epochs = 5
    if last_epoch >= target_epochs:
        print(json.dumps({'ok':True,'resumed':False,'reason':'already_complete','last_epoch':last_epoch}))
        return

    cfg = yaml.safe_load((ROOT/'configs/training.yaml').read_text())
    cfg = json.loads(json.dumps(cfg))
    cfg['seed'] = 42
    cfg['epochs'] = target_epochs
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
    cfg['checkpoint_dir'] = str(ckpt_dir)
    cfg['model']['input_strategy'] = 'five_channel_adapter'
    cfg['model']['adapter_spec'] = {'type':'FiveToThreeConvAdapter','in_channels':5,'out_channels':3,'kernel_size':1,'bias':True,'init':'kaiming_uniform_weight_uniform_bias','trainable':True}
    cfg['model']['band_indices'] = None
    cfg['loss']['class_weights'] = list(WEIGHTS)
    cfg['scheduler'] = {'name':'reduce_on_plateau','mode':'max','factor':0.5,'patience':2,'min_lr':1e-7}

    seed_everything(cfg['seed'])
    preproc = PreprocessingConfig()
    train_loader = build_dataloader('train', batch_size=cfg['batch_size'], shuffle=True, num_workers=0, pin_memory=False, seed=cfg['seed'], preprocessing_config=preproc, band_indices=None, augmentation_strategy='no_aug')
    val_loader = build_dataloader('val', batch_size=cfg['eval_batch_size'], shuffle=False, num_workers=0, pin_memory=False, seed=cfg['seed'], preprocessing_config=preproc, band_indices=None, augmentation_strategy='no_aug')

    full_train_loader = build_dataloader('train', batch_size=4, shuffle=False, num_workers=0, seed=42, preprocessing_config=preproc, band_indices=None)
    cw = compute_training_class_weights(full_train_loader, num_classes=4, ignore_index=255, device='cpu')

    model = build_model_from_config(cfg)
    engine = TrainingEngine(model=model, config=cfg, train_loader=train_loader, val_loader=val_loader)
    payload = engine.load(last_ckpt, strict=True)
    engine.history = history
    engine.best_val_macro_dice = payload.get('best_val_macro_dice')
    # infer best_epoch from history
    best_epoch = None
    best_dice = -1
    for r in history:
        md = r.get('val',{}).get('macro_dice')
        if md is not None and float(md) >= best_dice:
            best_dice = float(md); best_epoch = int(r['epoch'])
    engine.best_epoch = best_epoch
    # restore early stopping state approximately
    es = engine.early_stopping
    es.best = float(engine.best_val_macro_dice) if engine.best_val_macro_dice is not None else -float('inf')
    # bad_epochs: count epochs since best
    if best_epoch is not None:
        es.bad_epochs = max(0, last_epoch - best_epoch)
    else:
        es.bad_epochs = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for epoch in range(last_epoch + 1, target_epochs + 1):
        train_stats = engine.train_epoch(epoch)
        val_stats = engine.validate(epoch)
        macro_dice = val_stats.get('macro_dice')
        if macro_dice is None or not (macro_dice == macro_dice):
            raise RuntimeError(f'undefined val macro_dice at epoch {epoch}')
        macro_dice = float(macro_dice)
        improved = engine.early_stopping.update(macro_dice)
        if engine.best_val_macro_dice is None or macro_dice > engine.best_val_macro_dice:
            engine.best_val_macro_dice = macro_dice
            engine.best_epoch = epoch
            engine.save(ckpt_dir/'best.pt', epoch=epoch, is_best=True)
        engine.save(ckpt_dir/'last.pt', epoch=epoch, is_best=False)
        if engine.scheduler is not None:
            engine.scheduler.step(macro_dice)
        row = {'epoch': epoch, 'train': train_stats, 'val': val_stats, 'improved': improved, 'best_val_macro_dice': engine.best_val_macro_dice}
        engine.history.append(row)
        with history_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        if engine.early_stopping.should_stop:
            break
    elapsed = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated()/1024**2 if torch.cuda.is_available() else None
    summary = {
        'best_val_macro_dice': engine.best_val_macro_dice,
        'best_epoch': engine.best_epoch,
        'epochs_ran': len(engine.history),
        'history': engine.history,
        'elapsed_seconds_resume': elapsed,
        'peak_gpu_mem_mb_resume': peak_mem,
        'test_split_accessed': False,
        'class_weights_enabled': True,
        'class_weights': WEIGHTS,
        'class_weights_provenance': cw,
        'resumed_from_epoch': last_epoch,
    }
    (out_dir/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({'ok':True,'resumed_from_epoch':last_epoch,'epochs_ran':len(engine.history),'best_val_macro_dice':engine.best_val_macro_dice,'best_epoch':engine.best_epoch,'elapsed_seconds_resume':elapsed,'peak_gpu_mem_mb_resume':peak_mem}))

if __name__ == '__main__':
    main()