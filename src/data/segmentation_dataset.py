"""Real split-aware PyTorch Dataset for galaxy segmentation (D5).

This module connects the frozen D4 sample-level split CSVs, D1 FITS loader,
D3 deterministic preprocessing, and the SegFormer input contract.  It loads
one original galaxy sample at a time; it does not preload the full dataset.

Spatial policy
--------------
Original FITS samples in this benchmark are 208x208.  SegFormer accepts
arbitrary spatial sizes because the decoder upsamples logits back to the
input resolution, so D5 preserves the native 208x208 geometry by default.
No resizing or interpolation is applied to images or masks.  Each galaxy is
therefore one prepared sample, not multiple 256x256 patches.

Channel policy
--------------
D1 exposes five documented positional bands (g, r, i, z, y).  The pretrained
MiT-B0 stem expects three channels.  D5 does not make a hidden band
selection: by default all five bands are loaded and preprocessed in order.
An explicit ``band_indices`` configuration may select a subset for a
controlled experiment, but that choice must be documented by the caller.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import Dataset

from src.data.dataset_index import MANIFEST_COLUMNS, read_manifest, repo_root_default
from src.data.fits_loader import IMAGE_BAND_COUNT, IMAGE_BAND_NAMES, load_image_fits, load_mask_fits
from src.preprocessing.augmentation import build_augmentation_pipeline, build_strategy_config
from src.preprocessing.pipeline import PreprocessingConfig, preprocess_sample

__all__ = [
    "GalaxySegmentationDataset",
    "SPLIT_NAMES",
    "collate_galaxy_batch",
    "load_split_rows",
    "resolve_split_csv",
]

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")


class DatasetContractError(ValueError):
    """Raised when split records or dataset configuration are invalid."""


def resolve_split_csv(
    split: str,
    *,
    split_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> Path:
    """Return the path to a frozen D4 split CSV."""
    if split not in SPLIT_NAMES:
        raise DatasetContractError(
            f"split must be one of {SPLIT_NAMES}; received {split!r}."
        )
    root = Path(repo_root).resolve() if repo_root is not None else repo_root_default()
    base = Path(split_dir) if split_dir is not None else root / "dataset" / "metadata"
    if not base.is_absolute():
        base = (root / base).resolve()
    return base / f"{split}.csv"


def load_split_rows(split_csv: str | Path) -> list[dict[str, Any]]:
    """Read a split CSV and validate its required manifest columns."""
    path = Path(split_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        if fieldnames != MANIFEST_COLUMNS:
            raise DatasetContractError(
                f"Split CSV {path} has columns {fieldnames}; expected {MANIFEST_COLUMNS}."
            )
        rows: list[dict[str, Any]] = []
        for line_number, raw in enumerate(reader, start=2):
            try:
                row = {
                    "sample_id": str(raw["sample_id"]),
                    "image_path": str(raw["image_path"]),
                    "mask_path": str(raw["mask_path"]),
                    "height": int(raw["height"]),
                    "width": int(raw["width"]),
                }
            except (KeyError, TypeError, ValueError) as exc:
                raise DatasetContractError(
                    f"Invalid split row at {path}:{line_number}: {raw!r} ({exc})."
                ) from exc
            rows.append(row)
    if not rows:
        raise DatasetContractError(f"Split CSV is empty: {path}")
    return rows


def _validate_band_indices(band_indices: Sequence[int] | None) -> tuple[int, ...] | None:
    if band_indices is None:
        return None
    if isinstance(band_indices, (str, bytes)):
        raise DatasetContractError(
            "band_indices must be a sequence of integers or None; "
            f"received {type(band_indices).__name__}."
        )
    values = tuple(int(index) for index in band_indices)
    if not values:
        raise DatasetContractError("band_indices must not be empty.")
    allowed = set(range(IMAGE_BAND_COUNT))
    seen: set[int] = set()
    for index in values:
        if index not in allowed:
            raise DatasetContractError(
                f"band index {index} is outside 0..{IMAGE_BAND_COUNT - 1}."
            )
        if index in seen:
            raise DatasetContractError(f"duplicate band index {index} in {values!r}.")
        seen.add(index)
    return values


class GalaxySegmentationDataset(Dataset):
    """Map-style dataset over one frozen D4 split.

    Each item is loaded on demand from the original FITS files, passed through
    D3 preprocessing, and returned with sample/band metadata.

    Args:
        split: One of ``train``, ``val``, ``test``.  Used only to locate the
            default split CSV when ``split_csv`` is omitted.
        split_csv: Explicit path to a D4 split CSV.  When provided it takes
            precedence over ``split``.
        repo_root: Repository root.  Defaults to the inferred project root.
        manifest_csv: Optional D2 manifest path for cross-checking split rows.
        preprocessing_config: D3 ``PreprocessingConfig``.  Defaults to E0.
        band_indices: Explicit band selection.  ``None`` preserves all five
            documented bands in their original order.
        validate_paths: If true, verify image/mask files exist during init.
        strict_manifest: If true, require every split row to match the manifest
            exactly.
    """

    def __init__(
        self,
        split: str = "train",
        *,
        split_csv: str | Path | None = None,
        repo_root: str | Path | None = None,
        manifest_csv: str | Path | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
        band_indices: Sequence[int] | None = None,
        validate_paths: bool = True,
        strict_manifest: bool = True,
        augmentation_strategy: str = "no_aug",
        augmentation_seed: int = 42,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise DatasetContractError(
                f"split must be one of {SPLIT_NAMES}; received {split!r}."
            )
        self.split = split
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else repo_root_default()
        self.split_csv = (
            Path(split_csv)
            if split_csv is not None
            else resolve_split_csv(split, repo_root=self.repo_root)
        )
        if not self.split_csv.is_absolute():
            self.split_csv = (self.repo_root / self.split_csv).resolve()
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.band_indices = _validate_band_indices(band_indices)
        self.validate_paths = bool(validate_paths)
        self.strict_manifest = bool(strict_manifest)
        if not isinstance(augmentation_strategy, str):
            raise DatasetContractError(
                f"augmentation_strategy must be a string; got {type(augmentation_strategy).__name__}."
            )
        self.augmentation_strategy = augmentation_strategy.strip().lower()
        if not isinstance(augmentation_seed, int) or isinstance(augmentation_seed, bool) or augmentation_seed < 0:
            raise DatasetContractError("augmentation_seed must be a non-negative integer.")
        self.augmentation_seed = int(augmentation_seed)
        if self.split != "train":
            self.augmentation_strategy = "no_aug"
        if self.augmentation_strategy != "no_aug":
            build_strategy_config(self.augmentation_strategy)

        self.rows = load_split_rows(self.split_csv)
        self.sample_ids = [row["sample_id"] for row in self.rows]
        self._validate_split_rows()

        self.manifest_csv = (
            Path(manifest_csv)
            if manifest_csv is not None
            else self.repo_root / "dataset" / "metadata" / "manifest.csv"
        )
        if not self.manifest_csv.is_absolute():
            self.manifest_csv = (self.repo_root / self.manifest_csv).resolve()
        if self.strict_manifest:
            self._validate_against_manifest()

    def _validate_split_rows(self) -> None:
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()
        for index, row in enumerate(self.rows):
            sample_id = row["sample_id"]
            if not sample_id:
                raise DatasetContractError(f"Empty sample_id at split row {index}.")
            if sample_id in seen_ids:
                raise DatasetContractError(f"Duplicate sample_id in split: {sample_id!r}.")
            seen_ids.add(sample_id)

            for field in ("image_path", "mask_path"):
                value = row[field]
                if not value or Path(value).is_absolute() or "\\" in value:
                    raise DatasetContractError(
                        f"Split row {sample_id!r} has invalid {field}: {value!r}."
                    )
                if value in seen_paths:
                    raise DatasetContractError(
                        f"Path reused within split: {value!r} (sample {sample_id!r})."
                    )
                seen_paths.add(value)
                resolved = self.repo_root / value
                if self.validate_paths and not resolved.is_file():
                    raise FileNotFoundError(
                        f"Split row {sample_id!r} references missing {field}: {resolved}"
                    )

            if row["height"] < 1 or row["width"] < 1:
                raise DatasetContractError(
                    f"Split row {sample_id!r} has invalid shape "
                    f"{row['height']}x{row['width']}."
                )

    def _validate_against_manifest(self) -> None:
        if not self.manifest_csv.is_file():
            raise FileNotFoundError(
                f"Manifest CSV not found for split validation: {self.manifest_csv}"
            )
        manifest_rows = read_manifest(self.manifest_csv)
        manifest_by_id = {str(row["sample_id"]): dict(row) for row in manifest_rows}
        for row in self.rows:
            sample_id = row["sample_id"]
            manifest_row = manifest_by_id.get(sample_id)
            if manifest_row is None:
                raise DatasetContractError(
                    f"Split sample {sample_id!r} is missing from manifest {self.manifest_csv}."
                )
            expected = {
                "sample_id": sample_id,
                "image_path": row["image_path"],
                "mask_path": row["mask_path"],
                "height": row["height"],
                "width": row["width"],
            }
            manifest_expected = {
                "sample_id": str(manifest_row["sample_id"]),
                "image_path": str(manifest_row["image_path"]),
                "mask_path": str(manifest_row["mask_path"]),
                "height": int(manifest_row["height"]),
                "width": int(manifest_row["width"]),
            }
            if expected != manifest_expected:
                raise DatasetContractError(
                    f"Split row for {sample_id!r} does not match manifest row: "
                    f"split={expected!r}, manifest={manifest_expected!r}."
                )

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_row_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.repo_root / path)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self.rows)
        if index < 0 or index >= len(self.rows):
            raise IndexError(f"Dataset index {index} out of range [0, {len(self.rows)}).")
        row = self.rows[index]
        sample_id = row["sample_id"]
        image_path = self._resolve_row_path(row["image_path"])
        mask_path = self._resolve_row_path(row["mask_path"])

        try:
            image_result = load_image_fits(
                image_path,
                band_indices=self.band_indices,
                sample_id=sample_id,
            )
            mask_result = load_mask_fits(mask_path, sample_id=sample_id)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load sample {sample_id!r} "
                f"(image={image_path}, mask={mask_path}): {exc}"
            ) from exc

        original_shape = tuple(int(v) for v in image_result["shape"])
        expected_shape = (int(row["height"]), int(row["width"]))
        if original_shape != expected_shape:
            raise DatasetContractError(
                f"Sample {sample_id!r} shape {original_shape} does not match split "
                f"record {expected_shape}."
            )
        if tuple(int(v) for v in mask_result["shape"]) != original_shape:
            raise DatasetContractError(
                f"Sample {sample_id!r} image/mask shape mismatch: "
                f"image={original_shape}, mask={tuple(mask_result['shape'])}."
            )

        processed = preprocess_sample(image_result, mask_result, self.preprocessing_config)
        image = processed["image"]
        mask = processed["mask"]
        valid_mask = processed["valid_mask"]

        if not isinstance(image, torch.Tensor) or image.ndim != 3:
            raise DatasetContractError(f"Sample {sample_id!r} produced invalid image tensor.")
        if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
            raise DatasetContractError(f"Sample {sample_id!r} produced invalid mask tensor.")
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.ndim != 2:
            raise DatasetContractError(
                f"Sample {sample_id!r} produced invalid valid_mask tensor."
            )
        if image.shape[1:] != mask.shape or mask.shape != valid_mask.shape:
            raise DatasetContractError(
                f"Sample {sample_id!r} has spatial mismatch: image={tuple(image.shape)}, "
                f"mask={tuple(mask.shape)}, valid_mask={tuple(valid_mask.shape)}."
            )
        if mask.dtype != torch.int64:
            mask = mask.to(torch.int64)
        if valid_mask.dtype != torch.bool:
            valid_mask = valid_mask.to(torch.bool)

        if self.split == "train" and self.augmentation_strategy != "no_aug":
            # A local generator derived only from the experiment seed and dataset
            # index keeps augmentation reproducible without touching global RNG.
            local_seed = (
                self.augmentation_seed
                + index * 1_000_003
            ) & 0xFFFFFFFF
            generator = torch.Generator(device="cpu")
            generator.manual_seed(local_seed)
            pipeline = build_augmentation_pipeline(
                build_strategy_config(self.augmentation_strategy),
                split="train",
                generator=generator,
            )
            image, mask, valid_mask = pipeline(image, mask, valid_mask)

        prepared_shape = (int(image.shape[1]), int(image.shape[2]))
        band_indices = [int(i) for i in processed["band_indices"]]
        band_names = [str(name) for name in processed["band_names"]]

        return {
            "image": image.contiguous(),
            "mask": mask.contiguous(),
            "valid_mask": valid_mask.contiguous(),
            "sample_id": sample_id,
            "band_indices": band_indices,
            "band_names": band_names,
            "original_shape": original_shape,
            "prepared_shape": prepared_shape,
            "image_path": row["image_path"],
            "mask_path": row["mask_path"],
            "split": self.split,
            "preprocessing_digest": str(processed["config_digest"]),
        }


def collate_galaxy_batch(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate variable-metadata galaxy samples into a batch.

    All samples in a batch must share image/mask spatial dimensions.
    Metadata remains per-sample lists.
    """
    if not batch:
        raise DatasetContractError("Cannot collate an empty batch.")

    images = [item["image"] for item in batch]
    masks = [item["mask"] for item in batch]
    valid_masks = [item["valid_mask"] for item in batch]
    shapes = {tuple(image.shape) for image in images}
    if len(shapes) != 1:
        raise DatasetContractError(
            f"All images in a batch must share shape; received {sorted(shapes)!r}."
        )
    mask_shapes = {tuple(mask.shape) for mask in masks}
    if len(mask_shapes) != 1:
        raise DatasetContractError(
            f"All masks in a batch must share shape; received {sorted(mask_shapes)!r}."
        )

    return {
        "image": torch.stack(images, dim=0),
        "mask": torch.stack(masks, dim=0),
        "valid_mask": torch.stack(valid_masks, dim=0),
        "sample_id": [str(item["sample_id"]) for item in batch],
        "band_indices": [list(item["band_indices"]) for item in batch],
        "band_names": [list(item["band_names"]) for item in batch],
        "original_shape": [tuple(item["original_shape"]) for item in batch],
        "prepared_shape": [tuple(item["prepared_shape"]) for item in batch],
        "image_path": [str(item["image_path"]) for item in batch],
        "mask_path": [str(item["mask_path"]) for item in batch],
        "split": [str(item["split"]) for item in batch],
        "preprocessing_digest": [str(item["preprocessing_digest"]) for item in batch],
    }
