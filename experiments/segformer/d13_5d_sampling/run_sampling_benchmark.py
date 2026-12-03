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

from src.data.dataloader import build_dataloader, compute_training_sample_weights
from src.preprocessing.pipeline import PreprocessingConfig
from src.training.engine import TrainingEngine, build_model_from_config, compute_training_class_weights
from src.training.reproducibility import seed_everything


EXPERIMENT_ROOT = ROOT / "experiments" / "segformer" / "d13_5d_sampling"
WEIGHTS = [1.0348117735499913, 0.25, 0.25, 1.0]
STRATEGIES = ("uniform", "bar_presence", "weighted")


def git_value(arguments):
    try:
        result = subprocess.run(
            arguments,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip()
    except Exception as exc:
        return str(exc)


def build_config(strategy: str, epochs: int, output_dir: Path) -> dict:
    sampling = {
        "strategy": strategy,
        "strength": 2.0 if strategy == "bar_presence" else 1.0,
        "seed": 42,
        "per_class_weights": [1.0, 3.0, 1.0, 1.0] if strategy == "weighted" else None,
    }
    return {
        "seed": 42,
        "epochs": epochs,
        "batch_size": 2,
        "eval_batch_size": 2,
        "lr": 6e-5,
        "weight_decay": 0.01,
        "grad_clip_norm": 1.0,
        "amp": False,
        "patience": epochs,
        "min_delta": 0.0,
        "log_interval": 10,
        "device": "cuda",
        "checkpoint_dir": str(output_dir / "checkpoints"),
        "augmentation": "no_aug",
        "sampling": sampling,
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
        "scheduler": {
            "name": "reduce_on_plateau",
            "mode": "max",
            "factor": 0.5,
            "patience": 2,
            "min_lr": 1e-7,
        },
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
            "class_names": [
                "Galaxy center or core",
                "Galaxy bar",
                "Galaxy arms",
                "Star",
            ],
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


def gpu_smoke(preprocessing: PreprocessingConfig) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; D13.5D GPU benchmark cannot start.")

    smoke_loader = build_dataloader(
        "train",
        batch_size=1,
        shuffle=False,
        num_workers=0,
        seed=42,
        preprocessing_config=preprocessing,
        band_indices=None,
        augmentation_strategy="no_aug",
        sampling_strategy="uniform",
    )
    batch = next(iter(smoke_loader))
    cfg = build_config("uniform", 1, EXPERIMENT_ROOT / "uniform")
    model = build_model_from_config(cfg).cuda()
    batch = {
        key: value.cuda(non_blocking=False) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    logits = model(batch["image"])
    if logits.shape != (1, 4, 208, 208):
        raise RuntimeError(f"Unexpected smoke output shape: {tuple(logits.shape)}")
    return {
        "cuda_available": True,
        "gpu": torch.cuda.get_device_name(0),
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 3),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "batch_shape": list(batch["image"].shape),
        "logits_shape": list(logits.shape),
        "forward_finite": bool(torch.isfinite(logits).all()),
    }


def run_strategy(strategy: str, epochs: int) -> dict:
    output_dir = EXPERIMENT_ROOT / strategy
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_config(strategy, epochs, output_dir)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    seed_everything(cfg["seed"])
    preprocessing = PreprocessingConfig()
    train_loader = build_dataloader(
        "train",
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        seed=cfg["seed"],
        preprocessing_config=preprocessing,
        band_indices=None,
        augmentation_strategy=cfg["augmentation"],
        augmentation_seed=cfg["seed"],
        sampling_strategy=cfg["sampling"]["strategy"],
        sampling_seed=cfg["sampling"]["seed"],
        bar_presence_strength=cfg["sampling"]["strength"],
        per_class_sample_weights=cfg["sampling"]["per_class_weights"],
    )
    val_loader = build_dataloader(
        "val",
        batch_size=cfg["eval_batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        seed=cfg["seed"],
        preprocessing_config=preprocessing,
        band_indices=None,
        augmentation_strategy="no_aug",
        sampling_strategy="uniform",
    )

    sampling_metadata = compute_training_sample_weights(
        train_loader.dataset,
        strategy=cfg["sampling"]["strategy"],
        bar_presence_strength=cfg["sampling"]["strength"],
        per_class_sample_weights=cfg["sampling"]["per_class_weights"],
    )
    sampling_metadata["seed"] = cfg["seed"]

    class_weight_loader = build_dataloader(
        "train",
        batch_size=4,
        shuffle=False,
        num_workers=0,
        seed=42,
        preprocessing_config=preprocessing,
        band_indices=None,
        augmentation_strategy="no_aug",
        sampling_strategy="uniform",
    )
    class_weights = compute_training_class_weights(
        class_weight_loader,
        num_classes=4,
        ignore_index=255,
        device="cpu",
    )
    if class_weights["weights"] != WEIGHTS:
        raise RuntimeError(
            f"Historical D9.1 class weights changed: {class_weights['weights']} != {WEIGHTS}"
        )

    model = build_model_from_config(cfg)
    engine = TrainingEngine(
        model=model,
        config=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
    )

    metadata = {
        "experiment": f"d13_5d_sampling/{strategy}",
        "purpose": "Controlled GPU sampling comparison using the D9.1 CE+Dice configuration.",
        "seed": 42,
        "epochs_requested": epochs,
        "test_split_accessed": False,
        "test_split_present_in_loader": False,
        "sampling": cfg["sampling"],
        "augmentation": cfg["augmentation"],
        "loss": cfg["loss"],
        "class_weights": WEIGHTS,
        "class_weights_provenance": class_weights,
        "sampling_distribution": sampling_metadata,
        "hardware": {
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 3)
            if torch.cuda.is_available()
            else None,
        },
        "git": {
            "branch": git_value(["git", "branch", "--show-current"]),
            "head": git_value(["git", "rev-parse", "HEAD"]),
        },
    }
    (output_dir / "experiment_meta.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    summary = engine.fit()
    elapsed = time.time() - start
    peak_gpu_mb = (
        torch.cuda.max_memory_allocated() / 1024**2
        if torch.cuda.is_available()
        else None
    )

    summary["elapsed_seconds"] = elapsed
    summary["peak_gpu_mem_mb"] = peak_gpu_mb
    summary["test_split_accessed"] = False
    summary["sampling_distribution"] = sampling_metadata
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    history_rows = summary["history"]
    for row in history_rows:
        ordered = row.get("ordered_sample_ids", [])
        row["ordered_sample_id_count"] = len(ordered)
        row["ordered_sample_ids_unique"] = len(set(ordered))
        row["ordered_sample_ids_complete"] = (
            len(ordered) == len(train_loader.dataset)
            and len(set(ordered)) == len(train_loader.dataset)
        )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({
        "strategy": strategy,
        "epochs_ran": summary["epochs_ran"],
        "best_epoch": summary["best_epoch"],
        "best_val_macro_dice": summary["best_val_macro_dice"],
        "elapsed_seconds": elapsed,
        "peak_gpu_mem_mb": peak_gpu_mb,
        "test_split_accessed": False,
    }, indent=2))
    return summary


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in {"1", "5"}:
        raise SystemExit("Usage: run_sampling_benchmark.py <1|5>")
    epochs = int(sys.argv[1])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing CPU fallback.")

    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    preflight = gpu_smoke(PreprocessingConfig())
    (EXPERIMENT_ROOT / "gpu_preflight.json").write_text(
        json.dumps(preflight, indent=2),
        encoding="utf-8",
    )

    results = {}
    for strategy in STRATEGIES:
        results[strategy] = run_strategy(strategy, epochs)
    (EXPERIMENT_ROOT / "stage_summary.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
