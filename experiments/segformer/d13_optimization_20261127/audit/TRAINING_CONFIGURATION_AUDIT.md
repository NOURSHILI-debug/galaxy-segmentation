# D13.1 Training Configuration Audit

## Baseline config (D9.1 confirmation)
- Model: SegFormer-B0, pretrained `nvidia/mit-b0`, `FiveToThreeConvAdapter` 5->3 1x1 conv, 4 classes, ignore 255.
- Input: 5-band FITS, band_indices null, 208x208 native, E0 preprocessing (PreprocessingConfig default), no augmentation.
- Split: D4 frozen train/val/test 2015/432/432, seed 42.
- Optimizer: AdamW, lr 6e-5, weight_decay 0.01, grad_clip_norm 1.0.
- Scheduler: ReduceLROnPlateau mode=max factor=0.5 patience=2 min_lr=1e-7.
- Loss: CE+Dice 1.0/1.0, smooth 1e-6, present_only true, all_invalid_loss error, class_weights [1.0348117735499913,0.25,0.25,1.0] (training-only provenance).
- Metrics: num_classes 4, ignore 255, absent_class_policy exclude, macro Dice primary selection.
- Runtime: batch 2, eval_batch 2, num_workers 0, pin_memory false, AMP false, epochs 5, patience 5 (early stopping in config; not triggered).

## Engine behavior (`src/training/engine.py`)
- `seed_everything` called at `fit()` start only.
- Train: model.train(), gradient clip, scaler/AMP supported, finite loss/grad checks.
- Val: model.eval(), no_grad, same loss/metrics path.
- Best checkpoint selected by val macro_dice; saves `best.pt` and `last.pt`, writes `history.jsonl` and `summary.json`.
- Checkpoint includes model/optimizer/scheduler/epoch/best_val_macro_dice/config/metadata. No RNG states.

## Data/augmentation integration
- `GalaxySegmentationDataset` loads split CSV, D1 FITS, D3 preprocessing; returns image/mask/valid_mask. **No augmentation hook**.
- `build_dataloader` creates deterministic val/test order; train shuffle with generator seeded by `seed`.
- `src/preprocessing/augmentation.py` exists (DualCompose, hflip/vflip/rot90/photometric jitter/pad, synchronized image/mask/valid_mask, nearest for masks). `configs/augmentation.yaml` defines train aug disabled-by-default in effect? Actually train section has flips/rotate90 true but pipeline is not wired; current training runs never used it. Val/test false.
- **Finding**: augmentation pipeline is not integrated into dataset/engine; D13.3 must add an explicit, opt-in integration without changing default behavior.

## Model/adapter
- SegFormer-B0 with pretrained MiT-B0 encoder, 4-class decoder, logits upsampled bilinearly to input size. Raw logits returned.
- `FiveToThreeConvAdapter` 5->3 1x1 conv, Kaiming uniform init, trainable. Correct for 5-band input.
- `in_channels!=3` requires explicit adapter - safe guard.

## Test-set protection
- D9.1 script builds train/val loaders only and sets `test_split_accessed: false`. Good.
- `build_dataloaders` can build test, but training scripts must not call it for tuning. Audit confirms historical D9 scripts used train/val only. D13 scripts must enforce same.