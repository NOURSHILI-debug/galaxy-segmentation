# Figure 1 — Full Project Architecture

End-to-end data, learning, evaluation, and application layers. Component names
correspond to real modules in the repository.

```mermaid
flowchart TB
  subgraph DATA["1. Data layer"]
    RAW["Raw NASA Galaxy Segmentation FITS<br/>image: 5 HDUs, 208x208<br/>mask: 1 HDU, 208x208"]
    MAN["Manifest builder<br/>src/data/dataset_index.py<br/>manifest.csv: 2879 samples"]
    AUD["Deterministic audit<br/>src/data/dataset_audit.py<br/>audit_summary.json / mask_audit.json"]
    SPLIT["Class-presence stratified split<br/>src/data/split_dataset.py<br/>train 2015 / val 432 / test 432"]
  end

  subgraph PREP["2. Preprocessing layer"]
    PIPE["E0-E4 deterministic pipeline<br/>src/preprocessing/pipeline.py"]
    AUG["Synchronised augmentation<br/>src/preprocessing/augmentation.py<br/>train split only"]
  end

  subgraph LEARN["3. Learning layer"]
    DS["GalaxySegmentationDataset<br/>src/data/segmentation_dataset.py"]
    DL["Split-aware DataLoader<br/>src/data/dataloader.py"]
    ADAPT["FiveToThreeConvAdapter 5 to 3<br/>src/models/input_adapter.py"]
    MODEL["SegFormer-B0 encoder + custom MLP decoder<br/>src/models/segformer.py"]
    LOSS["Ignore-aware CE + Dice<br/>src/training/losses.py"]
    ENGINE["TrainingEngine<br/>src/training/engine.py"]
    CKPT["Checkpoint and summary<br/>src/training/checkpoint.py"]
  end

  subgraph EVAL["4. Evaluation layer"]
    MET["Count-based confusion-matrix metrics<br/>src/evaluation/metrics.py"]
    D10["D10 one-time test evaluation<br/>experiments/segformer/d10_final_evaluation_20261124"]
  end

  subgraph USE["5. Inference and application layer"]
    PRED["predict_fits and CLI<br/>src/inference/predict.py"]
    VIZ["Four-panel visualisation<br/>src/visualization/galaxy_viz.py"]
    API["FastAPI backend<br/>backend/app"]
    UI["React/Vite GALAXY LAB frontend<br/>frontend/src"]
  end

  RAW --> MAN --> AUD --> SPLIT
  SPLIT --> DS
  RAW --> DS
  DS --> PIPE --> AUG
  DS --> DL
  DL --> ENGINE
  ENGINE --> ADAPT --> MODEL --> LOSS --> ENGINE
  ENGINE --> CKPT
  CKPT --> MET --> D10
  CKPT --> PRED
  PRED --> VIZ
  PRED --> API --> UI

  AUG -. "enabled only when augmentation != no_aug" .-> DS
```

## Reading the diagram

- The frozen split CSV files are the single source of truth for which sample
  belongs to which split. They are created once by `split_dataset.py` and never
  regenerated during training.
- `GalaxySegmentationDataset` loads the raw FITS image and mask, applies the
  preprocessing configuration, and applies augmentation only for the training
  split when a strategy other than `no_aug` is selected.
- The adapter and decoder are trained together with the MiT-B0 encoder. The
  encoder is initialised from `nvidia/mit-b0`; the adapter and decoder start
  from random initialisation.
- Evaluation is logically separate from training. The D10 evaluation loaded the
  D9.1 `best.pt` checkpoint once and wrote `test_metrics.json`.
- Inference reuses the same checkpoint, preprocessing default, adapter, and
  model definition, but does not require a ground-truth mask.
