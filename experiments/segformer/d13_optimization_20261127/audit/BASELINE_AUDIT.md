# D13.1 Baseline Audit

## Scope
Audit-only inspection of SegFormer-B0 baseline (D8/D9A/D9.1), D4 splits, preprocessing, losses, metrics, training engine, checkpoint/reproducibility, and augmentation integration. **No training, no test-set evaluation, no historical artifact modification.**

## Repository / artifacts inspected
- Configs: `configs/dataset.yaml`, `configs/preprocessing.yaml`, `configs/augmentation.yaml`, `configs/loss.yaml`, `configs/training.yaml`, `configs/model.yaml`, `configs/metrics.yaml`
- Data/splits: `dataset/metadata/split_summary.json`, `dataset/metadata/class_mapping.json`, `dataset/metadata/{train,val,test}.csv`, decoded masks via `src.data.mask_decoder.decode_mask`
- Code: `src/data/segmentation_dataset.py`, `src/data/dataloader.py`, `src/preprocessing/augmentation.py`, `src/preprocessing/pipeline.py`, `src/models/segformer.py`, `src/models/input_adapter.py`, `src/training/losses.py`, `src/evaluation/metrics.py`, `src/training/engine.py`, `src/training/checkpoint.py`, `src/training/reproducibility.py`
- Experiments: D8 pilot, D9A, D9.1 confirmation, D10 official test metrics (read-only)
- Hardware: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB total, ~3800 MiB free at audit time

## D4 split integrity (frozen)
From `dataset/metadata/split_summary.json`:
- Split sizes: train 2015 (70%), val 432 (15%), test 432 (15%), total 2879.
- Integrity status: OK. No overlaps, complete coverage, deterministic ordering, relative posix paths, files exist.
- Class-aware presence-signature stratification at original sample level; pixel-level balance not guaranteed.

## Baseline performance (validation, best epoch)
| Run | Epochs | Best val macro Dice | Best epoch | Bar Dice | Bar Recall | Arms Dice | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| D8 pilot (unweighted CE+Dice) | 2 | 0.390861 | 2 | 0.342930 | 0.216399 | 0.869852 | 5-band adapter, E0 |
| D9A weighted CE+Dice | 5 | 0.564972 | 4 | 0.453775 | 0.350646 | 0.875893 | interrupted/resumed, shuffle-generator caveat |
| D9.1 confirmation (clean) | 5 | 0.587218 | 5 | 0.394434 | 0.260152 | 0.886307 | uninterrupted, same config intent as D9A |

## Official D10 test (frozen, read-only)
Macro Dice 0.606334, Macro IoU 0.462152, Pixel Acc 0.831347, 432 samples. Bar Dice 0.431649, Bar Recall 0.295599, Arms Dice 0.901585, Arms Recall 0.979083.

## Key audit findings
1. **Bar–Arms confusion is real and dominant**: D10 confusion shows GT bar -> pred arms 495,055 pixels (70% of bar support), while bar recall is 0.296. D9.1 val shows same pattern.
2. **Class weights are clipping-limited**: median-inverse-frequency with clip [0.25,4.0] gives bar=0.25, arms=0.25 (both clipped to floor). Bar and arms receive identical weights despite bar being ~3x rarer, so weighting does not specifically penalize bar->arms confusion.
3. **Dice loss is present-class averaged** (`present_only=True`) and uses same class weights as CE; CE also weighted. This double-weights by same vector - not wrong, but means weight choice strongly shapes both terms.
4. **Augmentation exists but is not integrated** in D5 dataset/dataloader/training engine; current training uses deterministic D3 preprocessing only. `configs/augmentation.yaml` has train flips/rotate90/photometric jitter disabled in val/test, but pipeline is not wired into `GalaxySegmentationDataset`.
5. **Checkpoint/reproducibility**: checkpoint saves model/optimizer/scheduler/epoch/best/config/metadata but **no RNG state** (python/numpy/torch/cuda/DataLoader generator). `fit()` calls `seed_everything` once at start; resuming from checkpoint will not restore RNG/DataLoader iteration state. D9A interruption caveat is consistent with this.
6. **No Focal/Tversky/class-aware sampler** implemented in `src/training/losses.py` or dataloader.
7. **Validation/test preprocessing identical** in configuration (default E0 PreprocessingConfig). Train/val loaders use same preprocessing_config; no train-only augmentation.
8. **Test split must remain untouched**. D9.1 script asserts train/val only; D10 is frozen.

## Audit verdict
Baseline is scientifically usable but has clear optimization opportunities: class-weight clipping/strategy, loss formulation (focal/tversky/combined), and unintegrated augmentation/sampling. Any new experiment must be isolated, validation-selected, and test-untouched.