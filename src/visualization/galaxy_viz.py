"""Reusable 4-panel galaxy segmentation visualization.

Colors are fixed for scientific consistency across all D11 figures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from src.data.mask_decoder import IGNORE_INDEX, NUM_CLASSES, TRAINING_ID_TO_CLASS_NAME

CLASS_NAMES = [TRAINING_ID_TO_CLASS_NAME[i] for i in range(NUM_CLASSES)]
# Fixed application-wide class palette (consistent across backend/frontend)
CLASS_COLORS = np.array(
    [
        [229, 57, 53],    # 0 core - red
        [251, 140, 0],    # 1 bar - orange
        [0, 188, 212],    # 2 arms - cyan
        [253, 216, 53],   # 3 star - yellow
    ],
    dtype=np.uint8,
)
IGNORE_COLOR = np.array([26, 26, 26], dtype=np.uint8)  # ignored/invalid (dark neutral)
INVALID_OVERLAY = np.array([128, 128, 128], dtype=np.uint8)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def make_display_image(image_5ch: Any, valid_mask: Any | None = None) -> np.ndarray:
    """Create a display RGB image from [C,H,W] or [H,W,C] tensor/array.

    Uses documented positional bands [1,2,3] (r,i,z in documented order) as
    an RGB-like composite for visualization only. Band identity is not
    FITS-header-verified; this is a display convenience, not a physical claim.
    Falls back to grayscale mean if fewer than 3 bands.
    """
    img = _to_numpy(image_5ch).astype(np.float32)
    if img.ndim == 3 and img.shape[0] <= 10 and img.shape[0] != img.shape[-1]:
        c, h, w = img.shape
        chw = img
    elif img.ndim == 3:
        h, w, c = img.shape
        chw = np.transpose(img, (2, 0, 1))
    else:
        raise ValueError(f"Expected 3D image, got {img.shape}")

    if c >= 3:
        idx = [1, 2, 3] if c >= 4 else [0, 1, 2]
        rgb = np.stack([chw[i] for i in idx], axis=-1)
    else:
        gray = chw.mean(axis=0)
        rgb = np.stack([gray, gray, gray], axis=-1)

    vm = None
    if valid_mask is not None:
        vm = _to_numpy(valid_mask).astype(bool)
        if vm.shape != rgb.shape[:2]:
            vm = None

    out = np.zeros_like(rgb, dtype=np.float32)
    for ch in range(3):
        band = rgb[..., ch]
        if vm is not None:
            vals = band[vm]
        else:
            vals = band[np.isfinite(band)]
        if vals.size == 0:
            lo, hi = 0.0, 1.0
        else:
            lo, hi = np.percentile(vals, [1, 99])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = float(vals.min()), float(vals.max())
                if hi <= lo:
                    hi = lo + 1.0
        out[..., ch] = np.clip((band - lo) / (hi - lo), 0, 1)
    out = (out * 255).astype(np.uint8)
    if vm is not None:
        out[~vm] = 0
    return out


def colorize_mask(mask: Any, valid_mask: Any | None = None) -> np.ndarray:
    """Colorize class mask [H,W] with ignore/invalid handling."""
    m = _to_numpy(mask)
    if m.ndim != 2:
        raise ValueError(f"Expected [H,W] mask, got {m.shape}")
    h, w = m.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    vm = np.ones((h, w), dtype=bool) if valid_mask is None else _to_numpy(valid_mask).astype(bool)
    for cid in range(NUM_CLASSES):
        rgb[(m == cid) & vm] = CLASS_COLORS[cid]
    rgb[m == IGNORE_INDEX] = IGNORE_COLOR
    rgb[~vm] = IGNORE_COLOR
    return rgb


def overlay_prediction(display_rgb: np.ndarray, pred_mask: Any, valid_mask: Any | None = None, alpha: float = 0.45) -> np.ndarray:
    base = display_rgb.astype(np.float32).copy()
    color = colorize_mask(pred_mask, valid_mask).astype(np.float32)
    m = _to_numpy(pred_mask)
    vm = np.ones(m.shape, dtype=bool) if valid_mask is None else _to_numpy(valid_mask).astype(bool)
    show = vm & (m != IGNORE_INDEX)
    base[show] = (1 - alpha) * base[show] + alpha * color[show]
    return np.clip(base, 0, 255).astype(np.uint8)


def save_class_legend(path: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(4, 2.2), dpi=150)
    handles = [Patch(facecolor=CLASS_COLORS[i] / 255.0, edgecolor="black", label=f"{i}: {CLASS_NAMES[i]}") for i in range(NUM_CLASSES)]
    handles.append(Patch(facecolor=IGNORE_COLOR / 255.0, edgecolor="white", label="255/invalid: ignore"))
    ax.legend(handles=handles, loc="center", frameon=False)
    ax.axis("off")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_four_panel(
    *,
    image_5ch: Any,
    gt_mask: Any | None,
    pred_mask: Any,
    valid_mask: Any | None = None,
    sample_id: str = "",
    title_extra: str = "",
    save_path: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    display = make_display_image(image_5ch, valid_mask)
    pred_rgb = colorize_mask(pred_mask, valid_mask)
    overlay = overlay_prediction(display, pred_mask, valid_mask)

    panels = [("Original (display composite)", display, None), ("Ground truth", None, gt_mask), ("Prediction", pred_rgb, None), ("Overlay", overlay, None)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=180)
    for ax, (title, img, mask) in zip(axes, panels):
        if img is not None:
            ax.imshow(img, interpolation="nearest")
        else:
            if mask is None:
                ax.imshow(np.zeros_like(display), interpolation="nearest")
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.imshow(colorize_mask(mask, valid_mask), interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    handles = [Patch(facecolor=CLASS_COLORS[i] / 255.0, edgecolor="black", label=f"{i}:{CLASS_NAMES[i]}") for i in range(NUM_CLASSES)]
    handles.append(Patch(facecolor=IGNORE_COLOR / 255.0, edgecolor="gray", label="ignore/invalid"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    t = f"Sample {sample_id}" if sample_id else "Sample"
    if title_extra:
        t += f" | {title_extra}"
    fig.suptitle(t, fontsize=11)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return save_path
