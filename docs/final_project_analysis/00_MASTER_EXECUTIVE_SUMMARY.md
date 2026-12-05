# Master Executive Summary

## Evidence status

**Verified** means supported directly by source code, split/audit artifacts, metrics JSON, checkpoints, tests, or Git history. **Supported by implementation** means a working component exists but no full comparative experiment proves its effect. **Reported** means a repository document makes a claim that should be cross-checked. **Planned** means no completed empirical result exists.

## Project

The project performs four-class pixel-level semantic segmentation of 208 x 208 Pan-STARRS galaxy FITS cutouts. It uses SegFormer-B0 with the pretrained NVIDIA MiT-B0 encoder and a learned five-band-to-three-channel adapter. The final trainable classes are Core, Bar, Arms, and Stars. Raw mask value 0 is treated as the project ignore label 255; raw values 1-4 map to training IDs 0-3.

## Verified achievements

1. The 2,879-image/mask manifest, 2,879 matched pairs, and 29 unmatched masks were audited. The frozen split is 2,015/432/432 with no overlap and exact class-presence-signature stratification.
2. The FITS loader, mask decoder, preprocessing pipeline, 5->3 adapter, SegFormer wrapper, training engine, ignore-aware losses, count-based metrics, checkpoint utilities, inference CLI, and qualitative visualizations are implemented.
3. The pretrained MiT-B0 encoder loaded all 192/192 encoder weights; only the ImageNet classification keys were unexpected.
4. A clean, uninterrupted D9.1 run trained for five epochs and selected the epoch-5 checkpoint with validation macro Dice **0.5872183224**.
5. Independent D10 evaluation of that checkpoint on 432 test galaxies produced pixel accuracy **0.8313472021**, macro Dice/F1 **0.6063342834**, and macro IoU **0.4621523333**.

## What can be presented confidently

- The D9.1 validation baseline and D10 test baseline are measured repository facts.
- D10 per-class Dice: Core 0.512678, Bar 0.431649, Arms 0.901585, Stars 0.579425.
- The main measured weakness is Bar recall 0.295599 and 495,055 ground-truth Bar pixels predicted as Arms.
- The frozen test set was evaluated once and must not be used for later model selection.
- D11 produced 17 selected test/validation prediction examples and a synthetic unseen-FITS inference demonstration.

## What must not be presented as completed optimization

- D13.2 loss candidates are implemented and have tests/pilot infrastructure, but no full 5-epoch candidate comparisons prove improvement.
- D13.3 augmentations are implemented and unit-tested, but no full measured augmentation benefit exists.
- D13.3/13.4 sampling candidates are implemented, but the available completed runs are short 1-epoch pipeline runs, not controlled optimized comparisons.
- D13.4 reports containing “expected,” “potential,” or target numerical ranges are hypotheses, not measured results.
- No SegFormer-B1/B2, U-Net, or DeepLabV3+ implementation and no fair comparative training exist.
- No multi-seed uncertainty estimate exists.

## Five strongest achievements

1. Complete five-band data contract and reproducible sample-level split.
2. Verified pretrained MiT-B0 transfer learning with an explicit 5->3 adapter.
3. Native 208 x 208 training with ignore-aware cross-entropy, Dice, and count-based metrics.
4. Independent D10 test evaluation with a preserved confusion matrix and per-class metrics.
5. Qualitative visual error analysis and a working unseen-FITS prediction CLI.

## Five concepts to master

1. Semantic segmentation and pixel-wise confusion matrices.
2. Dice versus IoU versus macro averaging.
3. Hierarchical Transformer features and SegFormer MLP fusion.
4. Ignore masks, valid masks, and data leakage.
5. Transfer learning versus fine-tuning and class imbalance.

## Five likely professor challenges

1. Why can 83.13% pixel accuracy coexist with a Bar Dice of 0.432?
2. Did training and test data leak or tune against test labels?
3. Is Bar-to-Arms confusion caused by morphology, labels, class weights, or limited capacity?
4. Why is a 5->3 adapter preferable to replacing or discarding bands?
5. What empirical evidence proves that D13 losses, augmentation, or sampling improve the baseline?

## Missing evidence

- Full 5-epoch loss, augmentation, sampling, and combination experiments.
- Multi-seed validation intervals.
- Independent external dataset or cross-observatory generalization test.
- Controlled pretraining ablation and architecture comparison.
- Complete per-sample D10 ground-truth predictions saved before D11 descriptive regeneration.

## Research story

The scientific baseline is established and technically credible. The defensible presentation should emphasize the implemented pipeline, verified baseline, and known Bar failure. Optimization ideas should be labeled as future work unless a future run produces checkpoint and validation evidence.
