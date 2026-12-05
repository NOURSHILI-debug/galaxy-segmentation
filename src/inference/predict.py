"""Standalone inference for unseen 5-band galaxy FITS images (D11.4).

Uses the exact D9.1 training architecture and preprocessing contract:
- 5-band FITS loading via D1 loader
- D3 preprocessing (default E0 as used in D8/D9.1 unless config overrides)
- FiveToThreeConvAdapter (5->3) + pretrained MiT-B0 SegFormer-B0
- 4-class logits, argmax prediction, ignore/invalid handling
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.fits_loader import load_image_fits
from src.data.mask_decoder import IGNORE_INDEX, NUM_CLASSES, TRAINING_ID_TO_CLASS_NAME
from src.preprocessing.pipeline import PreprocessingConfig, preprocess_image
from src.training.checkpoint import load_checkpoint
from src.training.engine import build_model_from_config
from src.visualization.galaxy_viz import make_display_image, overlay_prediction, colorize_mask, plot_four_panel


CLASS_NAMES = [TRAINING_ID_TO_CLASS_NAME[i] for i in range(NUM_CLASSES)]


def _resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_inference_model(checkpoint_path: str | Path, device: str | torch.device = "auto"):
    """Load model+config from checkpoint for inference. No weight updates."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    device = _resolve_device(device) if isinstance(device, str) else device
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("Checkpoint missing config dict.")
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        raise ValueError("Checkpoint config missing model dict.")
    inference_cfg = {**cfg, "model": {**model_cfg, "pretrained": False}}
    model = build_model_from_config(inference_cfg)
    load_checkpoint(ckpt_path, model=model, map_location=device, strict=True)
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt, device


def predict_fits(
    fits_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    device: str = "auto",
    preprocessing_config: PreprocessingConfig | None = None,
    save_visualization: bool = True,
    preloaded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict four-class segmentation for a new 5-band FITS image.

    No ground-truth mask is required. No metrics are computed.
    Returns metadata dict and writes PNG/NPY/JSON outputs.
    """
    fits_path = Path(fits_path)
    output_dir = Path(output_dir)
    if not fits_path.exists():
        raise FileNotFoundError(f"Input FITS not found: {fits_path}")

    if preloaded is not None:
        model = preloaded["model"]
        ckpt = preloaded["ckpt"]
        device = preloaded["device"]
    else:
        model, ckpt, device = load_inference_model(checkpoint_path, device=device)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    expected_strategy = model_cfg.get("input_strategy")
    band_indices = model_cfg.get("band_indices", None)
    if expected_strategy == "five_channel_adapter":
        band_indices = None  # preserve all 5 bands

    preproc = preprocessing_config or PreprocessingConfig()

    t0 = time.time()
    image_result = load_image_fits(fits_path, band_indices=band_indices)
    img = image_result["image"]
    valid = image_result.get("valid_mask")
    if not isinstance(img, torch.Tensor):
        img = torch.as_tensor(img)
    if img.ndim != 3:
        raise ValueError(f"Expected image [C,H,W], got {tuple(img.shape)}")
    if int(img.shape[0]) != 5 and expected_strategy == "five_channel_adapter":
        raise ValueError(f"Expected 5-band input for five_channel_adapter, got {img.shape[0]}")

    processed = preprocess_image(
        img,
        valid_mask=valid,
        config=preproc,
        sample_id=image_result.get("sample_id"),
        band_indices=image_result.get("band_indices"),
        band_names=image_result.get("band_names"),
    )
    x = processed["image"].unsqueeze(0).to(device)
    vm = processed["valid_mask"].unsqueeze(0).to(device) if processed.get("valid_mask") is not None else None

    with torch.no_grad():
        logits = model(x)
        if isinstance(logits, dict):
            logits = logits["logits"]
        if logits.shape[1] != NUM_CLASSES:
            raise RuntimeError(f"Expected {NUM_CLASSES} output channels, got {logits.shape[1]}")
        probs = torch.softmax(logits.float(), dim=1)
        pred = probs.argmax(dim=1).squeeze(0).to(torch.int64).cpu()
        prob_map = probs.squeeze(0).cpu()

    valid_np = processed["valid_mask"].cpu().numpy().astype(bool) if processed.get("valid_mask") is not None else np.ones(pred.shape, dtype=bool)
    pred_np = pred.numpy().copy()
    pred_np[~valid_np] = IGNORE_INDEX

    invalid_pixels = int((~valid_np).sum())
    total_pixels = int(valid_np.size)
    valid_pixels = int(valid_np.sum())
    class_pixel_counts = {str(i): int(((pred_np == i) & valid_np).sum()) for i in range(NUM_CLASSES)}
    class_pixel_proportions = {str(i): (class_pixel_counts[str(i)] / valid_pixels if valid_pixels > 0 else None) for i in range(NUM_CLASSES)}

    elapsed = time.time() - t0
    sample_id = str(image_result.get("sample_id") or fits_path.stem)
    out_base = output_dir / sample_id
    out_base.mkdir(parents=True, exist_ok=True)

    # Save numpy prediction
    npy_path = out_base / "prediction.npy"
    np.save(npy_path, pred_np.astype(np.int64))
    prob_npy_path = out_base / "class_probabilities.npy"
    np.save(prob_npy_path, prob_map.numpy().astype(np.float32))

    # Save mask PNG
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mask_rgb = colorize_mask(pred_np, valid_np)
    mask_png = out_base / "predicted_mask.png"
    plt.imsave(mask_png, mask_rgb)

    display_rgb = make_display_image(processed["image"], processed.get("valid_mask"))
    orig_png = out_base / "original_display.png"
    plt.imsave(orig_png, display_rgb)
    overlay_rgb = overlay_prediction(display_rgb, pred_np, valid_np)
    overlay_png = out_base / "overlay.png"
    plt.imsave(overlay_png, overlay_rgb)

    if save_visualization:
        fig_path = out_base / "four_panel.png"
        plot_four_panel(
            image_5ch=processed["image"],
            gt_mask=None,
            pred_mask=pred_np,
            valid_mask=valid_np,
            sample_id=sample_id,
            title_extra="unseen FITS inference (no ground truth)",
            save_path=fig_path,
        )
    else:
        fig_path = None

    metadata = {
        "input_filename": fits_path.name,
        "input_path": str(fits_path),
        "sample_id": sample_id,
        "input_dimensions": [int(img.shape[1]), int(img.shape[2])],
        "n_bands": int(img.shape[0]),
        "band_indices": list(image_result.get("band_indices", [])) if image_result.get("band_indices") is not None else None,
        "band_names": list(image_result.get("band_names", [])) if image_result.get("band_names") is not None else None,
        "checkpoint_path": str(Path(checkpoint_path)),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_best_val_macro_dice": ckpt.get("best_val_macro_dice"),
        "model_architecture": model_cfg.get("name"),
        "encoder_checkpoint": model_cfg.get("encoder_checkpoint"),
        "input_strategy": model_cfg.get("input_strategy"),
        "adapter_spec": model_cfg.get("adapter_spec"),
        "num_classes": NUM_CLASSES,
        "class_ids": list(range(NUM_CLASSES)),
        "class_names": CLASS_NAMES,
        "ignore_index": IGNORE_INDEX,
        "device": str(device),
        "inference_runtime_seconds": elapsed,
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "invalid_pixel_count": invalid_pixels,
        "class_pixel_counts_valid_only": class_pixel_counts,
        "class_pixel_proportions_valid_only": class_pixel_proportions,
        "class_proportions_note": "Proportions are pixel counts over valid pixels in this image; not calibrated class probabilities.",
        "preprocessing": {
            "config_type": type(preproc).__name__,
            "config_dict": preproc.to_dict() if hasattr(preproc, "to_dict") else str(preproc),
            "applied_operations": processed.get("applied_operations"),
            "config_digest": processed.get("config_digest"),
        },
        "outputs": {
            "prediction_npy": str(npy_path),
            "class_probabilities_npy": str(prob_npy_path),
            "predicted_mask_png": str(mask_png),
            "original_display_png": str(orig_png),
            "overlay_png": str(overlay_png),
            "four_panel_png": str(fig_path) if fig_path else None,
        },
    }
    json_path = out_base / "metadata.json"
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata["outputs"]["metadata_json"] = str(json_path)
    return metadata


def main(argv=None):
    ap = argparse.ArgumentParser(description="Predict 4-class segmentation for a 5-band galaxy FITS image.")
    ap.add_argument("--input", required=True, help="Path to input 5-band FITS image")
    ap.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    ap.add_argument("--output-dir", default="outputs/inference", help="Output directory")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    args = ap.parse_args(argv)

    meta = predict_fits(args.input, args.checkpoint, args.output_dir, device=args.device)
    print(json.dumps({
        "ok": True,
        "sample_id": meta["sample_id"],
        "output_dir": str(Path(meta["outputs"]["metadata_json"]).parent),
        "predicted_mask_png": meta["outputs"]["predicted_mask_png"],
        "overlay_png": meta["outputs"]["overlay_png"],
        "metadata_json": meta["outputs"]["metadata_json"],
        "runtime_seconds": meta["inference_runtime_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()