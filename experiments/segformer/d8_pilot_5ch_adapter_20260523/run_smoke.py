import json, os, time, platform, sys
from pathlib import Path
import torch, yaml
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from torch.utils.data import DataLoader, Subset
from src.data.segmentation_dataset import GalaxySegmentationDataset
from src.data.dataloader import build_dataloader
from src.preprocessing.pipeline import PreprocessingConfig
from src.training.engine import TrainingEngine, build_model_from_config, compute_training_class_weights
from src.training.reproducibility import seed_everything

def main():
    cfg = yaml.safe_load((ROOT/'configs/training.yaml').read_text())
    cfg = json.loads(json.dumps(cfg))
    cfg['epochs'] = 1
    cfg['batch_size'] = 2
    cfg['eval_batch_size'] = 2
    cfg['checkpoint_dir'] = str(ROOT/'experiments/segformer/d8_pilot_5ch_adapter_20260523/smoke_checkpoints')
    cfg['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg['log_interval'] = 1
    Path(cfg['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    seed_everything(cfg['seed'])
    preproc = PreprocessingConfig()
    train_ds = GalaxySegmentationDataset('train', repo_root=ROOT, preprocessing_config=preproc, band_indices=None)
    val_ds = GalaxySegmentationDataset('val', repo_root=ROOT, preprocessing_config=preproc, band_indices=None)
    train_subset = Subset(train_ds, list(range(8)))
    val_subset = Subset(val_ds, list(range(4)))
    train_loader = DataLoader(train_subset, batch_size=2, shuffle=False, collate_fn=__import__('src.data.segmentation_dataset',fromlist=['collate_galaxy_batch']).collate_galaxy_batch)
    val_loader = DataLoader(val_subset, batch_size=2, shuffle=False, collate_fn=__import__('src.data.segmentation_dataset',fromlist=['collate_galaxy_batch']).collate_galaxy_batch)
    model = build_model_from_config(cfg)
    engine = TrainingEngine(model=model, config=cfg, train_loader=train_loader, val_loader=val_loader)
    # class weights provenance from full train split only
    full_train_loader = build_dataloader('train', batch_size=4, shuffle=False, num_workers=0, seed=42, preprocessing_config=preproc, band_indices=None)
    cw = compute_training_class_weights(full_train_loader, num_classes=4, ignore_index=255, device='cpu')
    batch = next(iter(train_loader))
    imgs = batch['image']
    masks = batch['mask']
    valid = batch['valid_mask']
    assert imgs.shape[1] == 5, imgs.shape
    assert masks.dtype == torch.long
    assert valid.dtype == torch.bool
    with torch.no_grad():
        logits = engine._forward_logits(imgs.to(engine.device))
    assert logits.shape == (imgs.shape[0], 4, imgs.shape[2], imgs.shape[3])
    train_stats = engine.train_epoch(1)
    val_stats = engine.validate(1)
    ckpt = engine.save(Path(cfg['checkpoint_dir'])/'smoke.pt', epoch=1, is_best=False)
    payload = engine.load(ckpt, strict=True)
    result = {
        'ok': True,
        'device': str(engine.device),
        'train_samples': len(train_subset),
        'val_samples': len(val_subset),
        'batch_image_shape': list(imgs.shape),
        'logits_shape': list(logits.shape),
        'train_loss': train_stats['loss'],
        'val_loss': val_stats['loss'],
        'val_macro_dice': val_stats['macro_dice'],
        'checkpoint': str(ckpt),
        'checkpoint_epoch': payload['epoch'],
        'input_strategy': cfg['model']['input_strategy'],
        'band_count': imgs.shape[1],
        'class_weights_provenance': cw,
        'torch': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    out = ROOT/'experiments/segformer/d8_pilot_5ch_adapter_20260523/smoke_result.json'
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
if __name__ == '__main__':
    main()