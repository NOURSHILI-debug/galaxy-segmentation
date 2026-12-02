"""D10 final test-set evaluation (PREPARED, NOT EXECUTED).

Safety: this script refuses to run without --execute --confirm-test-evaluation.
It evaluates ONLY the frozen D4 test split using the selected D9.1 best checkpoint.
No training, no tuning, no threshold search, no test-based model selection.
"""

from __future__ import annotations

import argparse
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

from src.data.dataloader import build_dataloader  # noqa: E402
from src.evaluation.metrics import SegmentationMetrics  # noqa: E402
from src.preprocessing.pipeline import PreprocessingConfig  # noqa: E402
from src.training.engine import build_model_from_config  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402


SELECTED_CHECKPOINT = ROOT / "experiments/segformer/d9_expA_confirmation_20261124/full/checkpoints/best.pt"
OUT_DIR = ROOT / "experiments/segformer/d10_final_evaluation_20261124"


def git(cmd):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        return r.stdout.strip()
    except Exception as e:
        return str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="Required to run evaluation")
    ap.add_argument("--confirm-test-evaluation", action="store_true", help="Required explicit confirmation")
    ap.add_argument("--dry-run", action="store_true", help="Validate paths/config/checkpoint metadata only; no test data loading")
    args = ap.parse_args()

    cfg_path = OUT_DIR / "evaluation_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if not args.dry_run and not (args.execute and args.confirm_test_evaluation):
        raise SystemExit(
            "Refusing to run D10. Use --dry-run for metadata checks, or "
            "--execute --confirm-test-evaluation for the one-time final test evaluation."
        )

    if not SELECTED_CHECKPOINT.exists():
        raise FileNotFoundError(f"Selected checkpoint missing: {SELECTED_CHECKPOINT}")

    ckpt = torch.load(SELECTED_CHECKPOINT, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt.get("config", {})
    model_cfg = ckpt_cfg.get("model", {})
    # Basic checkpoint audit
    assert ckpt.get("epoch") == 5
    assert abs(float(ckpt.get("best_val_macro_dice")) - 0.5872183223848647) < 1e-9
    assert model_cfg.get("input_strategy") == "five_channel_adapter"
    assert model_cfg.get("num_classes") == 4

    if args.dry_run:
        # No test data loading. Only metadata/path checks.
        test_csv = ROOT / cfg["data"]["test_split_csv"]
        train_csv = ROOT / cfg["data"]["train_split_csv"]
        val_csv = ROOT / cfg["data"]["val_split_csv"]
        for p in [test_csv, train_csv, val_csv, cfg_path, SELECTED_CHECKPOINT]:
            if not Path(p).exists():
                raise FileNotFoundError(p)
        print(json.dumps({
            "ok": True,
            "dry_run": True,
            "checkpoint_epoch": ckpt.get("epoch"),
            "checkpoint_best_val_macro_dice": ckpt.get("best_val_macro_dice"),
            "input_strategy": model_cfg.get("input_strategy"),
            "test_csv_exists": test_csv.exists(),
        }))
        return

    # --- One-time final evaluation ---
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preproc = PreprocessingConfig()

    # Build model from checkpoint config to preserve exact training semantics
    model = build_model_from_config(ckpt_cfg)
    load_checkpoint(SELECTED_CHECKPOINT, model=model, map_location=device, strict=True)
    model = model.to(device)
    model.eval()

    # Test loader only. No train/val evaluation here.
    test_loader = build_dataloader(
        "test",
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=bool(cfg["data"].get("pin_memory", False)),
        seed=42,
        preprocessing_config=preproc,
        band_indices=None,
        augmentation_strategy="no_aug",
    )

    metrics = SegmentationMetrics(ckpt_cfg.get("metrics", cfg["metrics"]))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    n_samples = 0
    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            target = batch["mask"].to(device)
            valid = batch.get("valid_mask")
            if valid is not None:
                valid = valid.to(device)
            logits = model(images)
            if isinstance(logits, dict):
                logits = logits["logits"]
            metrics.update(logits, target, valid, from_logits=True)
            n_samples += int(images.shape[0])
    elapsed = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else None
    result = metrics.compute()
    summary = {
        "experiment": "d10_final_evaluation_20261124",
        "checkpoint": str(SELECTED_CHECKPOINT.relative_to(ROOT)),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_best_val_macro_dice": ckpt.get("best_val_macro_dice"),
        "split": "test",
        "n_samples": n_samples,
        "elapsed_seconds": elapsed,
        "peak_gpu_mem_mb": peak_mem,
        "test_split_accessed": True,
        "tuning_performed": False,
        "metrics": result,
        "git": {"branch": git(["git", "branch", "--show-current"]), "head": git(["git", "rev-parse", "HEAD"])},
        "hardware": {
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    (OUT_DIR / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "n_samples": n_samples,
        "macro_dice": result.get("macro_dice"),
        "macro_iou": result.get("macro_iou"),
        "pixel_accuracy": result.get("pixel_accuracy"),
        "elapsed_seconds": elapsed,
    }))


if __name__ == "__main__":
    main()