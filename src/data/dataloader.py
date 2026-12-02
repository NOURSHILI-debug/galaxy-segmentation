"""Split-aware DataLoader factory for the D5 galaxy dataset.

This module builds PyTorch DataLoaders over :class:`GalaxySegmentationDataset`
without regenerating or reshuffling the frozen D4 splits.  Validation and test
ordering are deterministic; training shuffling is controlled by an explicit
generator seed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import random
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset_index import repo_root_default
from src.data.segmentation_dataset import (
    GalaxySegmentationDataset,
    SPLIT_NAMES,
    collate_galaxy_batch,
)
from src.preprocessing.pipeline import PreprocessingConfig
from src.data.fits_loader import load_mask_fits

__all__ = [
    "build_dataloader",
    "build_dataloaders",
    "compute_training_sample_weights",
]


def _augmentation_worker_init(seed: int, worker_id: int) -> None:
    worker_seed = (seed + worker_id) & 0xFFFFFFFF
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _coerce_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer; received {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0; received {value!r}.")
    return value


def build_dataloader(
    split: str,
    *,
    batch_size: int = 2,
    shuffle: bool | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    seed: int = 42,
    repo_root: str | Path | None = None,
    split_csv: str | Path | None = None,
    manifest_csv: str | Path | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    band_indices: list[int] | tuple[int, ...] | None = None,
    dataset_kwargs: Mapping[str, Any] | None = None,
    augmentation_strategy: str = "no_aug",
    augmentation_seed: int | None = None,
) -> DataLoader:
    """Build a DataLoader for one frozen split.

    Args:
        split: ``train``, ``val``, or ``test``.
        batch_size: Batch size.  The D5 integration default is 2.
        shuffle: Defaults to ``split == "train"``.
        num_workers: Defaults to 0 for Windows reliability.
        pin_memory: Forwarded to DataLoader; default false.
        drop_last: Forwarded to DataLoader; default false.
        seed: Seed for the training shuffle generator.
        repo_root: Repository root for split/manifest resolution.
        split_csv: Optional explicit split CSV path.
        manifest_csv: Optional explicit manifest CSV path.
        preprocessing_config: D3 preprocessing config.
        band_indices: Explicit selected band indices or ``None`` for all five.
        dataset_kwargs: Additional keyword args for ``GalaxySegmentationDataset``.

    Returns:
        A configured :class:`torch.utils.data.DataLoader`.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}; received {split!r}.")
    batch_size = _coerce_positive_int("batch_size", batch_size)
    if batch_size == 0:
        raise ValueError("batch_size must be >= 1.")
    num_workers = _coerce_positive_int("num_workers", num_workers)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer; received {type(seed).__name__}.")

    resolved_shuffle = (split == "train") if shuffle is None else bool(shuffle)
    root = Path(repo_root).resolve() if repo_root is not None else repo_root_default()
    extra = dict(dataset_kwargs or {})
    augmentation_seed_value = seed if augmentation_seed is None else augmentation_seed

    dataset = GalaxySegmentationDataset(
        split=split,
        split_csv=split_csv,
        repo_root=root,
        manifest_csv=manifest_csv,
        preprocessing_config=preprocessing_config,
        band_indices=band_indices,
        augmentation_strategy=augmentation_strategy,
        augmentation_seed=augmentation_seed_value,
        **extra,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": resolved_shuffle,
        "num_workers": num_workers,
        "pin_memory": bool(pin_memory),
        "drop_last": bool(drop_last),
        "collate_fn": collate_galaxy_batch,
    }
    # A generator is valid for both shuffle modes; it makes ordering explicit.
    kwargs["generator"] = generator
    if num_workers > 0:
        kwargs["worker_init_fn"] = partial(_augmentation_worker_init, seed)
    if num_workers > 0:
        kwargs["persistent_workers"] = False
    return DataLoader(**kwargs)


def build_dataloaders(
    *,
    batch_size: int = 2,
    eval_batch_size: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    seed: int = 42,
    repo_root: str | Path | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    band_indices: list[int] | tuple[int, ...] | None = None,
    dataset_kwargs: Mapping[str, Any] | None = None,
    augmentation_strategy: str = "no_aug",
    augmentation_seed: int | None = None,
) -> dict[str, DataLoader]:
    """Build train/val/test DataLoaders from frozen D4 splits."""
    eval_batch = batch_size if eval_batch_size is None else eval_batch_size
    common: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
        "seed": seed,
        "repo_root": repo_root,
        "preprocessing_config": preprocessing_config,
        "band_indices": band_indices,
        "dataset_kwargs": dataset_kwargs,
        "augmentation_strategy": augmentation_strategy,
        "augmentation_seed": seed if augmentation_seed is None else augmentation_seed,
    }
    return {
        "train": build_dataloader("train", batch_size=batch_size, shuffle=True, **common),
        "val": build_dataloader("val", batch_size=eval_batch, shuffle=False, **common),
        "test": build_dataloader("test", batch_size=eval_batch, shuffle=False, **common),
    }
