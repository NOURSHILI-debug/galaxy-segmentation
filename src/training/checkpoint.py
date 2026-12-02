"""Checkpoint save/load/resume utilities for D7.

Checkpoints are local trusted artifacts.  They include model/optimizer/scheduler
state and experiment metadata, but never raw FITS files or whole datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch


class CheckpointError(ValueError):
    """Raised for invalid or incompatible checkpoints."""


REQUIRED_KEYS = {
    "model_state",
    "optimizer_state",
    "scheduler_state",
    "epoch",
    "best_val_macro_dice",
    "config",
    "metadata",
}


def _as_path(path: str | Path) -> Path:
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any = None,
    epoch: int,
    best_val_macro_dice: float | None,
    config: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Save a training checkpoint."""
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise CheckpointError(f"epoch must be a non-negative integer; got {epoch!r}.")
    if best_val_macro_dice is not None:
        best_val_macro_dice = float(best_val_macro_dice)

    payload: dict[str, Any] = {
        "format_version": 1,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
        "epoch": int(epoch),
        "best_val_macro_dice": best_val_macro_dice,
        "config": dict(config),
        "metadata": dict(metadata or {}),
    }
    if extra:
        payload["extra"] = dict(extra)

    out = _as_path(path)
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    map_location: str | torch.device | None = "cpu",
    strict: bool = True,
    expected_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and optionally restore model/optimizer/scheduler."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")

    try:
        payload = torch.load(p, map_location=map_location, weights_only=False)
    except Exception as e:  # pragma: no cover - depends on torch error types
        raise CheckpointError(f"Failed to load checkpoint {p}: {e}") from e

    if not isinstance(payload, dict):
        raise CheckpointError("Checkpoint payload must be a dict.")
    missing = REQUIRED_KEYS - set(payload.keys())
    if missing:
        raise CheckpointError(f"Checkpoint missing keys: {sorted(missing)}")

    if expected_config is not None:
        # Only check critical compatibility keys to avoid brittle full equality.
        ck_cfg = payload.get("config", {})
        for key in ("model", "num_classes", "ignore_index", "input_strategy", "band_indices"):
            if key in expected_config and key in ck_cfg and expected_config[key] != ck_cfg[key]:
                raise CheckpointError(
                    f"Checkpoint config mismatch for {key!r}: expected {expected_config[key]!r}, got {ck_cfg[key]!r}."
                )

    if model is not None:
        state = payload["model_state"]
        incompatible = model.load_state_dict(state, strict=strict)
        payload["_incompatible_keys"] = incompatible
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("scheduler_state") is not None and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(payload["scheduler_state"])

    return payload
