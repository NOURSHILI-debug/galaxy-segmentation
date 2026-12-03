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


def compute_training_sample_weights(
    dataset: GalaxySegmentationDataset,
    *,
    strategy: str = "uniform",
    bar_presence_strength: float = 1.0,
    per_class_sample_weights: Mapping[int, float] | list[float] | tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Compute training-only image-level sampling weights.

    This function explicitly requires a train split and reads only the masks
    referenced by that training dataset. It never reads validation/test masks.
    Presence and pixel-frequency statistics are reported separately.
    """
    if not isinstance(dataset, GalaxySegmentationDataset):
        raise TypeError("dataset must be GalaxySegmentationDataset.")
    if dataset.split != "train":
        raise ValueError("Sampling weights may only be computed from the training split.")
    strategy = str(strategy).strip().lower()
    if strategy not in {"uniform", "bar_presence", "weighted"}:
        raise ValueError(f"unsupported sampling strategy {strategy!r}.")
    if not isinstance(bar_presence_strength, (int, float)):
        raise TypeError("bar_presence_strength must be numeric.")
    strength = float(bar_presence_strength)
    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError("bar_presence_strength must be finite and nonnegative.")
    if strength > 10.0:
        raise ValueError("bar_presence_strength must not exceed 10.0.")

    presence_counts = np.zeros(4, dtype=np.int64)
    pixel_counts = np.zeros(4, dtype=np.int64)
    presence_flags: list[list[bool]] = []

    for row in dataset.rows:
        mask_path = dataset._resolve_row_path(row["mask_path"])
        decoded = load_mask_fits(mask_path, sample_id=row["sample_id"])
        mask = decoded["mask"]
        if mask.dtype != torch.int64:
            mask = mask.to(torch.int64)
        effective = mask[mask != 255]
        present = [False, False, False, False]
        for c in range(4):
            count = int(torch.count_nonzero(effective == c).item())
            pixel_counts[c] += count
            present[c] = count > 0
            if present[c]:
                presence_counts[c] += 1
        presence_flags.append(present)

    n_samples = len(presence_flags)
    if n_samples == 0:
        raise ValueError("Training dataset is empty; cannot compute sampling weights.")

    if strategy == "uniform":
        weights = [1.0] * n_samples
        effective_class_weights = [1.0] * 4
    elif strategy == "bar_presence":
        effective_class_weights = [1.0] * 4
        weights = [
            1.0 + strength if present[1] else 1.0
            for present in presence_flags
        ]
    else:
        if per_class_sample_weights is None:
            fractions = presence_counts.astype(np.float64) / float(n_samples)
            effective_class_weights = [
                float(np.clip(1.0 / np.sqrt(max(float(fraction), 1e-12)), 0.25, 4.0))
                for fraction in fractions
            ]
        elif isinstance(per_class_sample_weights, Mapping):
            effective_class_weights = []
            for c in range(4):
                if c not in per_class_sample_weights:
                    raise ValueError(f"per_class_sample_weights missing class {c}.")
                value = float(per_class_sample_weights[c])
                if not np.isfinite(value) or value < 0.0:
                    raise ValueError("per_class_sample_weights must contain finite nonnegative values.")
                effective_class_weights.append(value)
        else:
            if len(per_class_sample_weights) != 4:
                raise ValueError("per_class_sample_weights must contain exactly 4 values.")
            effective_class_weights = []
            for value in per_class_sample_weights:
                value = float(value)
                if not np.isfinite(value) or value < 0.0:
                    raise ValueError("per_class_sample_weights must contain finite nonnegative values.")
                effective_class_weights.append(value)
        weights = [
            1.0 + sum(
                effective_class_weights[c] for c, present in enumerate(flags) if present
            )
            for flags in presence_flags
        ]

    weight_tensor = torch.as_tensor(weights, dtype=torch.float64)
    if not bool(torch.isfinite(weight_tensor).all()):
        raise ValueError("Computed sampling weights contain non-finite values.")
    if bool((weight_tensor < 0).any()):
        raise ValueError("Computed sampling weights contain negative values.")
    if float(weight_tensor.sum().item()) <= 0.0:
        raise ValueError("Computed sampling weights have zero total.")

    bar_count = int(presence_counts[1])
    return {
        "strategy": strategy,
        "seed": int(dataset.augmentation_seed),
        "bar_presence_strength": strength if strategy == "bar_presence" else None,
        "per_class_sample_weights": effective_class_weights,
        "weights": [float(w) for w in weights],
        "normalization": "image_weight = 1 + sum(per-class weights for present classes)",
        "epoch_sampling": "WeightedRandomSampler without replacement: every training sample is selected once per epoch, in a weight-biased order.",
        "training_only": True,
        "split": "train",
        "n_samples": n_samples,
        "image_presence_counts": presence_counts.tolist(),
        "image_presence_fractions": (presence_counts.astype(np.float64) / float(n_samples)).tolist(),
        "pixel_counts": pixel_counts.tolist(),
        "bar_present_samples": bar_count,
        "bar_present_fraction": bar_count / float(n_samples),
    }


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
    sampling_strategy: str = "uniform",
    sampling_seed: int | None = None,
    bar_presence_strength: float = 1.0,
    per_class_sample_weights: Mapping[int, float] | list[float] | tuple[float, ...] | None = None,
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
    sampling_seed_value = seed if sampling_seed is None else sampling_seed
    sampling_strategy = str(sampling_strategy).strip().lower()
    if sampling_strategy not in {"uniform", "bar_presence", "weighted"}:
        raise ValueError(
            f"unsupported sampling strategy {sampling_strategy!r}; "
            "expected uniform, bar_presence, or weighted."
        )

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

    sampling_metadata: dict[str, Any] = {
        "strategy": "uniform",
        "training_only": True,
        "split": split,
    }
    if split == "train" and sampling_strategy != "uniform":
        weights_metadata = compute_training_sample_weights(
            dataset,
            strategy=sampling_strategy,
            bar_presence_strength=bar_presence_strength,
            per_class_sample_weights=per_class_sample_weights,
        )
        sampler_generator = torch.Generator()
        sampler_generator.manual_seed(sampling_seed_value)
        kwargs["sampler"] = WeightedRandomSampler(
            weights=weights_metadata["weights"],
            num_samples=len(dataset),
            replacement=False,
            generator=sampler_generator,
        )
        kwargs.pop("shuffle", None)
        sampling_metadata = weights_metadata
        sampling_metadata["seed"] = sampling_seed_value
    elif split == "train":
        sampling_metadata["seed"] = sampling_seed_value

    loader = DataLoader(**kwargs)
    loader.sampling_metadata = sampling_metadata
    return loader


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
    sampling_strategy: str = "uniform",
    sampling_seed: int | None = None,
    bar_presence_strength: float = 1.0,
    per_class_sample_weights: Mapping[int, float] | list[float] | tuple[float, ...] | None = None,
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
        "sampling_strategy": sampling_strategy,
        "sampling_seed": seed if sampling_seed is None else sampling_seed,
        "bar_presence_strength": bar_presence_strength,
        "per_class_sample_weights": per_class_sample_weights,
    }
    return {
        "train": build_dataloader("train", batch_size=batch_size, shuffle=True, **common),
        "val": build_dataloader("val", batch_size=eval_batch, shuffle=False, **common),
        "test": build_dataloader("test", batch_size=eval_batch, shuffle=False, **common),
    }
