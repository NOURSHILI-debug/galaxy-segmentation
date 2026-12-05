# Figure 5 — Transfer Learning and Fine-Tuning Workflow

The reported final run is D9.1: full fine-tuning of MiT-B0 plus the adapter and
decoder, with training-only class-weighted CE+Dice loss.

```mermaid
sequenceDiagram
  autonumber
  participant CFG as Config and seed
  participant DATA as Frozen splits and DataLoader
  participant MODEL as Adapter + MiT-B0 + decoder
  participant OPT as AdamW + scheduler
  participant LOOP as TrainingEngine
  participant VAL as Validation
  participant CKPT as Checkpoint store

  CFG->>CFG: seed_everything(42)
  CFG->>MODEL: build SegFormer-B0
  MODEL->>MODEL: load nvidia/mit-b0 pretrained weights
  MODEL->>MODEL: initialise 5-to-3 adapter and decoder
  CFG->>DATA: load train.csv / val.csv, no test split
  DATA->>DATA: E0 preprocessing, native 208x208, no_aug
  CFG->>OPT: AdamW lr 6e-5, weight decay 0.01
  CFG->>LOOP: CE+Dice, ignore 255, class weights from train counts

  loop epoch 1..5
    LOOP->>DATA: iterate training batches
    DATA->>MODEL: image [B,5,208,208], mask [B,208,208]
    MODEL->>LOOP: logits [B,4,208,208]
    LOOP->>LOOP: CE + Dice, backward, grad clip 1.0, AdamW step
    LOOP->>VAL: evaluate validation split
    VAL->>LOOP: macro Dice with absent-class exclude
    alt validation macro Dice improved
      LOOP->>CKPT: save best.pt and history record
    else not improved
      LOOP->>CKPT: update last checkpoint and history only
    end
    LOOP->>OPT: ReduceLROnPlateau step on macro Dice
  end

  CKPT->>CKPT: write summary.json and experiment_meta.json
```

## Transfer-learning configuration

| Item | Value | Status |
|---|---|---|
| Pretrained encoder | `nvidia/mit-b0` | Loaded with `from_pretrained` |
| Encoder trainable | `True` | Full fine-tuning, not feature extraction |
| Adapter | `FiveToThreeConvAdapter`, trainable | Random init, trained end-to-end |
| Decoder | Custom MLP decoder, trainable | Random init, trained end-to-end |
| Optimizer | AdamW | `src/training/engine.py` |
| Learning rate | `6e-5` | D9.1 |
| Weight decay | `0.01` | D9.1 |
| Batch size | 2 | D9.1 |
| Gradient clipping | 1.0 | D9.1 |
| AMP | `false` | D9.1 |
| Scheduler | ReduceLROnPlateau, mode max, factor 0.5, patience 2, min_lr 1e-7 | D9.1 |
| Loss | CE + Dice, both weight 1.0 | D9.1 |
| Class weights | `[1.0348, 0.25, 0.25, 1.0]` | Computed from training split only |
| Epochs | 5 | D9.1 |
| Selection metric | Validation macro Dice | Best checkpoint at epoch 5 |
| Test split during training | Not loaded | `test_split_accessed: false` |

## Freeze vs fine-tune

The code supports `encoder_trainable=False` (feature-extraction mode) via
`freeze_encoder()`, but the reported run uses `encoder_trainable=True`. No
controlled frozen-vs-finetuned ablation exists, so the report makes no claim
that full fine-tuning is better than freezing for this dataset.
