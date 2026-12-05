# 05 — Transfer Learning and Fine-Tuning

This document explains how the pretrained SegFormer-B0 model was adapted and
optimised, including the exact hyperparameters, the training engine, checkpoint
selection, reproducibility controls, and the boundary between what was actually
run and what was only configured.

---

## 1. Transfer-learning strategy

The project uses **full fine-tuning** of a pretrained encoder:

| Component | Initialisation | Trainable |
|---|---|---|
| MiT-B0 encoder | `nvidia/mit-b0` ImageNet weights | Yes |
| 5-to-3 adapter | Kaiming-uniform random | Yes |
| Stage projections | Default PyTorch linear init | Yes |
| Fusion convolution / BatchNorm | Default init | Yes |
| Prediction head | Default init | Yes |

The encoder is not frozen. The adapter and decoder are trained from scratch and
learn to work with the pretrained features.

### 1.1 Why this is transfer learning

The encoder already encodes generic visual structure from ImageNet: edges,
textures, blobs, and multi-scale patterns. Fine-tuning adapts those features to
astronomical images and to the four galaxy classes. Without pretraining, the
small dataset (2,015 training samples) and short training schedule (5 epochs)
would be unlikely to produce useful features.

### 1.2 Why the adapter is necessary

The pretrained stem expects three channels. The dataset provides five. The
adapter is a learned linear projection that preserves all five bands. It is
trained jointly with the encoder and decoder, so the model can learn which
spectral combinations are useful for the segmentation task.

### 1.3 Freeze vs fine-tune

The code supports both:

```python
model.freeze_encoder()    # feature extraction
model.unfreeze_encoder()  # full fine-tuning
```

The reported run uses full fine-tuning. There is no controlled frozen-encoder
ablation in the repository, so the report does not claim that full fine-tuning
is superior for this task.

---

## 2. Training configuration

### 2.1 D9.1 configuration

| Hyperparameter | Value |
|---|---|
| Seed | 42 |
| Epochs | 5 |
| Batch size | 2 |
| Evaluation batch size | 2 |
| Optimizer | AdamW |
| Learning rate | 6e-5 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| AMP | `false` |
| Scheduler | ReduceLROnPlateau |
| Scheduler mode | `max` |
| Scheduler factor | 0.5 |
| Scheduler patience | 2 |
| Scheduler min LR | 1e-7 |
| Augmentation | `no_aug` |
| Sampling | Uniform |
| Loss | CE + Dice |
| CE weight | 1.0 |
| Dice weight | 1.0 |
| Dice smooth | 1e-6 |
| Class weights | `[1.0348117735499913, 0.25, 0.25, 1.0]` |
| Ignore index | 255 |
| Absent-class policy | `exclude` |
| Selection metric | Validation macro Dice |
| Device | CUDA (RTX 3050 Laptop, 4 GB) |

### 2.2 Why these values

- **AdamW** decouples weight decay from the adaptive gradient update and is a
  standard choice for transformer fine-tuning.
- **6e-5** is a conservative learning rate for fine-tuning a pretrained
  transformer on a small dataset.
- **Batch size 2** fits the 4 GB GPU with a 208x208 five-channel input and a
  52x52 decoder grid.
- **Gradient clipping 1.0** stabilises transformer training.
- **AMP disabled** avoids mixed-precision complications on the available
  hardware and keeps the run simple and reproducible.
- **ReduceLROnPlateau** lowers the learning rate when validation macro Dice
  stops improving.
- **Five epochs** is a short pilot schedule, not a fully converged training run.

### 2.3 Class weights

The weights are computed from training-split pixel counts only:

```text
counts: [17293, 3654361, 11275263, 17895]
effective_pixels: 14964812
weights: [1.0348117735499913, 0.25, 0.25, 1.0]
```

The computation is inverse-frequency with median normalisation and clipping to
`[0.25, 4.0]`. Bar and arms both reach the lower clip. This is a design choice
worth discussing in a defense: it prevents the dominant arms class from
receiving an extreme weight, but it also gives bar and arms the same weight
despite their different behaviour.

### 2.4 Loss

The combined loss is:

```text
L = 1.0 * L_CE + 1.0 * L_Dice
```

Cross-entropy is ignore-aware and uses the class weights. Dice is computed per
present class and averaged. The effective pixel set is:

```text
E = valid_mask AND (target != 255)
```

Invalid and ignored pixels never contribute.

### 2.5 Loss variants not used in the final run

The repository implements focal loss and Tversky loss, and unit tests cover
them. They are **not** part of the reported D9.1 run. The report does not claim
that focal or Tversky loss improves results. Any D13 artifact that lists
expected focal/Tversky metrics is explicitly hypothetical.

---

## 3. Training engine

`src/training/engine.py` implements `TrainingEngine`.

### 3.1 Responsibilities

- validate the training configuration,
- build the model from config,
- build the loss from config,
- build the optimizer and scheduler,
- run training and validation epochs,
- accumulate metrics,
- save the best checkpoint by validation macro Dice,
- write history and summary artifacts,
- record hardware and git metadata.

### 3.2 Per-epoch flow

```text
for epoch in 1..epochs:
    model.train()
    for batch in train_loader:
        image, mask, valid_mask = batch
        logits = model(image)
        loss = criterion(logits, mask, valid_mask)
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            logits = model(image)
            metrics.update(logits, mask, valid_mask)

    val_macro_dice = metrics.compute()["macro_dice"]
    scheduler.step(val_macro_dice)

    if val_macro_dice > best:
        save_checkpoint(best.pt)
```

The engine does not touch the test split.

### 3.3 Checkpoint contents

`src/training/checkpoint.py` saves:

| Key | Content |
|---|---|
| `model_state` | Model state dict |
| `optimizer_state` | Optimizer state dict |
| `scheduler_state` | Scheduler state dict |
| `epoch` | Epoch number |
| `best_val_macro_dice` | Best validation score |
| `config` | Full training config |
| `metadata` | Experiment metadata |

Checkpoints are local trusted artifacts. They do not include raw FITS files or
the dataset.

### 3.4 Resume behaviour

The engine supports resuming from a checkpoint. D9A was interrupted and resumed,
and the D12 report notes that the shuffle-generator state was not restored. This
is why D9A is treated as weaker reproducibility evidence than D9.1, which ran
uninterrupted.

---

## 4. Reproducibility

### 4.1 Seed control

`src/training/reproducibility.py` provides `seed_everything(seed)`. The reported
runs use seed 42.

### 4.2 Data order

Training uses a seeded generator for shuffling. Validation and test loaders are
deterministic and unshuffled.

### 4.3 Augmentation seed

When augmentation is enabled, each sample uses a local generator seeded by

```text
augmentation_seed + index * 1_000_003
```

This avoids global RNG interference and makes augmentation reproducible per
sample.

### 4.4 Determinism caveats

The repository does not claim bitwise determinism across all hardware and
library versions. GPU operations, cuDNN kernels, and library updates can produce
small numerical differences. The run artifacts record the git commit, platform,
Python version, PyTorch version, and GPU so that differences can be diagnosed.

### 4.5 Environment discrepancy

The historical D9.1 and D10 artifacts record:

```text
Python 3.12.10
torch 2.14.1+cu126
CUDA build 12.6
GPU NVIDIA GeForce RTX 3050 Laptop GPU
```

The current environment used for this documentation audit reports:

```text
Python 3.13.3
torch 2.6.0+cu126
torchvision 0.21.0+cpu
transformers 5.24.1
astropy 8.0.3
```

The `torch 2.14.1` value in the artifacts is unusual and may be a typo or a
custom build label. It should not be repeated as a verified package version
without checking the original environment. The report treats the artifact
values as historical metadata and the current values as the documentation
environment.

---

## 5. Training progression

### 5.1 D8 — unweighted pilot

| Property | Value |
|---|---|
| Purpose | Feasibility of the 5-to-3 adapter |
| Epochs | 2 |
| Loss | Unweighted CE + Dice |
| Best val macro Dice | 0.3908609148608032 |
| Best epoch | 2 |
| Test accessed | No |

D8 showed that the pipeline could train and that the adapter did not break the
pretrained encoder.

### 5.2 D9A — weighted pilot

| Property | Value |
|---|---|
| Purpose | Test training-only class weights |
| Epochs | 5 |
| Best val macro Dice | 0.564972 |
| Best epoch | 4 |
| Caveat | Interrupted and resumed; shuffle-generator state not restored |
| Test accessed | No |

D9A showed a large improvement over D8, but the resume caveat weakens its
reproducibility.

### 5.3 D9.1 — clean confirmation

| Property | Value |
|---|---|
| Purpose | Uninterrupted confirmation of D9A |
| Epochs | 5 |
| Best val macro Dice | 0.5872183223848647 |
| Best epoch | 5 |
| Test accessed | No |
| Peak GPU memory | 183.25 MB |

Per-epoch validation macro Dice:

```text
epoch 1: 0.37815
epoch 2: 0.34852
epoch 3: 0.48420
epoch 4: 0.56991
epoch 5: 0.58722
```

The non-monotonic early behaviour is normal for a short fine-tuning run. The
best score is at the final epoch, which suggests the model had not clearly
plateaued.

### 5.4 Comparison caveat

The D8-to-D9.1 improvement is large, but the comparison is not a clean
single-variable ablation:

- D8 trained for 2 epochs; D9.1 trained for 5.
- D8 used unweighted loss; D9.1 used class weights.
- D8 and D9.1 share the same architecture, preprocessing, split, and seed.

The report describes the improvement as **associated with** class weighting and
longer training, not as proof that class weighting alone caused it.

---

## 6. Incomplete and hypothetical runs

### 6.1 `final_b0_20261202`

This directory contains a 5-epoch CUDA configuration, but only 3 epochs were
logged:

| Epoch | Train loss | Val macro Dice | Improved |
|---:|---:|---:|---|
| 1 | 1.3391 | 0.382337628035817 | Yes |
| 2 | 1.0970 | 0.35864017916154634 | No |
| 3 | 1.0117 | 0.47172568326228453 | Yes |

There is no `summary.json`. The run is incomplete/interrupted and must not be
reported as the final model.

### 6.2 D13.3 and D13.4

The comparison JSON files contain expected or hypothetical metric values. The
D13.4 selection document explicitly states that the environment had no GPU and
that the experiments were not completed. These artifacts are planning documents,
not measurements. They must never be presented as results.

### 6.3 D13.5d sampling benchmark

This is a real GPU run, but each strategy trained for only one epoch:

| Strategy | Best val macro Dice |
|---|---:|
| Uniform | 0.4216686851000393 |
| Bar-presence | 0.25940663654623963 |
| Weighted | 0.3225499687984989 |

It is a screening experiment, not a final comparison.

---

## 7. Training entry points

### 7.1 `src/training/train.py`

This module is an intentional placeholder. Its `main()` raises `RuntimeError`
explaining that real training must be launched only through the validated
engine and approved experiment protocol. It is not the script used for D8/D9.

### 7.2 Experiment scripts

The real runs were launched by experiment-specific scripts under
`experiments/segformer/`. These scripts construct a validated config, build the
DataLoaders, instantiate `TrainingEngine`, run training, and write the summary
and metadata artifacts.

### 7.3 `src/evaluation/evaluate.py`

This file is **empty (0 lines)**. The official D10 evaluation was performed by
`experiments/segformer/d10_final_evaluation_20261124/run_d10_evaluation.py`.
Anyone reading the repository should not expect `src/evaluation/evaluate.py` to
contain the evaluation logic.

---

## 8. Practical training constraints

| Constraint | Consequence |
|---|---|
| 4 GB GPU | Batch size 2; AMP off; short runs |
| 208x208 input | 52x52 decoder grid; manageable memory |
| 2,015 training samples | Transfer learning is essential |
| Severe class imbalance | Weighted loss and macro selection |
| Short schedule | Results are pilot-scale, not converged |
| Single seed | No variance estimate |

The D9.1 peak GPU memory of 183.25 MB is far below the 4 GB limit. The batch
size was likely chosen for stability and simplicity rather than pure memory
necessity. A larger batch could be attempted in future work, but it would
change the optimisation dynamics and require a new controlled run.

---

## 9. What the fine-tuning evidence supports

**Supported:**

- The model can be trained end-to-end with a pretrained encoder and a learned
  five-to-three adapter.
- Training converges on the frozen split within five epochs.
- Validation macro Dice improves from 0.391 (D8) to 0.587 (D9.1).
- The checkpoint selected on validation achieves 0.606 test macro Dice in the
  one-time D10 evaluation.

**Not supported:**

- That the model is fully converged.
- That class weighting alone caused the improvement.
- That five epochs is sufficient for this dataset.
- That the result generalises to other telescopes, surveys, or splits.
- That focal, Tversky, or augmentation would improve results.
- That the preprocessing research question has been answered.

---

## 10. Summary table

| Question | Answer |
|---|---|
| Pretrained model | MiT-B0 (`nvidia/mit-b0`) |
| Fine-tuning mode | Full fine-tuning |
| Adapter trained | Yes |
| Decoder trained | Yes |
| Optimizer | AdamW |
| Learning rate | 6e-5 |
| Batch size | 2 |
| Epochs | 5 |
| Loss | Class-weighted CE + Dice |
| Selection | Validation macro Dice |
| Best val macro Dice | 0.5872183223848647 |
| Best epoch | 5 |
| Test used during training | No |
| Final test evaluation | D10, one time |
| Test macro Dice | 0.6063342833945118 |
