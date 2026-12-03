import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.data.dataloader import build_dataloader
from src.evaluation.metrics import SegmentationMetrics
from src.preprocessing.pipeline import PreprocessingConfig
from src.training.checkpoint import load_checkpoint
from src.training.engine import TrainingEngine, build_model_from_config, compute_training_class_weights
from src.training.reproducibility import seed_everything


OUT = ROOT / "experiments" / "segformer" / "final_b0_20261202"
WEIGHTS = [1.0348117735499913, 0.25, 0.25, 1.0]


def git_value(args):
    try:
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    except Exception as exc:
        return str(exc)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback.")

    OUT.mkdir(parents=True, exist_ok=True)
    checkpoints = OUT / "checkpoints"
    cfg = {
        "seed": 42,
        "epochs": 5,
        "batch_size": 2,
        "eval_batch_size": 2,
        "lr": 6e-5,
        "weight_decay": 0.01,
        "grad_clip_norm": 1.0,
        "amp": False,
        "patience": 5,
        "min_delta": 0.0,
        "log_interval": 10,
        "device": "cuda",
        "checkpoint_dir": str(checkpoints),
        "augmentation": "no_aug",
        "sampling": {"strategy": "uniform", "strength": 1.0, "seed": 42, "per_class_weights": None},
        "model": {
            "name": "segformer_b0",
            "encoder_checkpoint": "nvidia/mit-b0",
            "pretrained": True,
            "num_classes": 4,
            "ignore_index": 255,
            "input_strategy": "five_channel_adapter",
            "band_indices": None,
            "adapter_spec": {
                "type": "FiveToThreeConvAdapter",
                "in_channels": 5,
                "out_channels": 3,
                "kernel_size": 1,
                "bias": True,
                "init": "kaiming_uniform_weight_uniform_bias",
                "trainable": True,
            },
        },
        "optimizer": {"name": "adamw"},
        "scheduler": {"name": "reduce_on_plateau", "mode": "max", "factor": 0.5, "patience": 2, "min_lr": 1e-7},
        "loss": {
            "num_classes": 4,
            "ignore_index": 255,
            "loss_type": "ce_dice",
            "ce_weight": 1.0,
            "dice_weight": 1.0,
            "dice_smooth": 1e-6,
            "class_weights": WEIGHTS,
            "present_only": True,
            "all_invalid_loss": "error",
        },
        "metrics": {
            "num_classes": 4,
            "ignore_index": 255,
            "absent_class_policy": "exclude",
            "class_names": ["Galaxy center or core", "Galaxy bar", "Galaxy arms", "Star"],
        },
        "data": {
            "splits": {
                "train": "dataset/metadata/train.csv",
                "val": "dataset/metadata/val.csv",
                "test": "dataset/metadata/test.csv",
            },
            "num_workers": 0,
            "pin_memory": False,
        },
    }
    (OUT / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    seed_everything(42)
    preprocessing = PreprocessingConfig()
    train_loader = build_dataloader(
        "train", batch_size=2, shuffle=True, num_workers=0, pin_memory=False,
        seed=42, preprocessing_config=preprocessing, band_indices=None,
        augmentation_strategy="no_aug", augmentation_seed=42,
        sampling_strategy="uniform", sampling_seed=42,
    )
    val_loader = build_dataloader(
        "val", batch_size=2, shuffle=False, num_workers=0, pin_memory=False,
        seed=42, preprocessing_config=preprocessing, band_indices=None,
        augmentation_strategy="no_aug",
    )
    weight_loader = build_dataloader(
        "train", batch_size=4, shuffle=False, num_workers=0, seed=42,
        preprocessing_config=preprocessing, band_indices=None,
        augmentation_strategy="no_aug", sampling_strategy="uniform",
    )
    class_weights = compute_training_class_weights(weight_loader, num_classes=4, ignore_index=255, device="cpu")
    if class_weights["weights"] != WEIGHTS:
        raise RuntimeError(f"Class weights changed: {class_weights['weights']} != {WEIGHTS}")

    model = build_model_from_config(cfg)
    model = model.cuda()
    smoke = model(torch.randn(1, 5, 208, 208).cuda())
    if smoke.shape != (1, 4, 208, 208) or not torch.isfinite(smoke).all():
        raise RuntimeError("GPU smoke test failed.")

    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    engine = TrainingEngine(model=model, config=cfg, train_loader=train_loader, val_loader=val_loader)
    summary = engine.fit()
    elapsed = time.time() - started
    peak = torch.cuda.max_memory_allocated() / 1024**2

    summary["elapsed_seconds"] = elapsed
    summary["peak_gpu_mem_mb"] = peak
    summary["test_split_accessed"] = False
    summary["class_weights_provenance"] = class_weights
    summary["hardware"] = {
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 3),
    }
    summary["git"] = {
        "branch": git_value(["git", "branch", "--show-current"]),
        "head": git_value(["git", "rev-parse", "HEAD"]),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "smoke": "passed",
        "epochs_ran": summary["epochs_ran"],
        "best_epoch": summary["best_epoch"],
        "best_val_macro_dice": summary["best_val_macro_dice"],
        "elapsed_seconds": elapsed,
        "peak_gpu_mem_mb": peak,
        "test_split_accessed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
