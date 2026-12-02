"""D5 tests for the real split-aware GalaxySegmentationDataset."""

from __future__ import annotations

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits

from src.data.dataloader import build_dataloader
from src.data.dataset_index import MANIFEST_COLUMNS
from src.data.segmentation_dataset import (
    DatasetContractError,
    GalaxySegmentationDataset,
    collate_galaxy_batch,
    load_split_rows,
)
from src.preprocessing.pipeline import PreprocessingConfig


def _write_image(path: Path, *, height: int = 208, width: int = 208, fill: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdus = [fits.PrimaryHDU(np.full((height, width), fill, dtype=np.float32))]
    for band in range(1, 5):
        hdus.append(fits.ImageHDU(np.full((height, width), fill + band, dtype=np.float32)))
    fits.HDUList(hdus).writeto(path, overwrite=True)


def _write_mask(path: Path, *, height: int = 208, width: int = 208) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((height, width), dtype=np.float64)
    mask[:20, :20] = 1
    mask[20:40, :20] = 2
    mask[:20, 20:40] = 3
    mask[20:30, 20:30] = 4
    mask[100:110, 100:110] = 0  # raw 0 -> ignore 255
    fits.PrimaryHDU(mask).writeto(path, overwrite=True)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


class _TempRepo(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="d5_ds_")
        self.root = Path(self.tmp)
        self.raw = self.root / "dataset" / "raw"
        self.meta = self.root / "dataset" / "metadata"
        self.raw.mkdir(parents=True)
        self.meta.mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_sample(self, sample_id: str, *, height: int = 208, width: int = 208) -> dict:
        image_rel = f"dataset/raw/imagedata_{sample_id}.fits"
        mask_rel = f"dataset/raw/mask_{sample_id}.fits"
        _write_image(self.root / image_rel, height=height, width=width)
        _write_mask(self.root / mask_rel, height=height, width=width)
        return {
            "sample_id": sample_id,
            "image_path": image_rel,
            "mask_path": mask_rel,
            "height": height,
            "width": width,
        }

    def make_splits(self, rows: list[dict], *, train=2, val=1, test=1):
        splits = {
            "train": rows[:train],
            "val": rows[train : train + val],
            "test": rows[train + val : train + val + test],
        }
        for name, split_rows in splits.items():
            _write_csv(self.meta / f"{name}.csv", split_rows)
        _write_csv(self.meta / "manifest.csv", rows)
        return splits


class TestGalaxySegmentationDataset(_TempRepo):
    def test_training_augmentation_strategies_preserve_contract(self):
        rows = [self.make_sample(f"s-{i:03d}") for i in range(4)]
        self.make_splits(rows, train=2, val=1, test=1)

        for strategy in ("no_aug", "hflip", "vflip", "rotate90", "combined"):
            ds = GalaxySegmentationDataset(
                "train",
                repo_root=self.root,
                augmentation_strategy=strategy,
                augmentation_seed=42,
            )
            item = ds[0]
            self.assertEqual(tuple(item["image"].shape), (5, 208, 208))
            self.assertEqual(tuple(item["mask"].shape), (208, 208))
            self.assertEqual(tuple(item["valid_mask"].shape), (208, 208))
            self.assertEqual(item["mask"].dtype, torch.int64)
            self.assertEqual(item["valid_mask"].dtype, torch.bool)
            self.assertTrue(set(item["mask"].unique().tolist()).issubset({0, 1, 2, 3, 255}))

    def test_fixed_seed_reproduces_hflip_and_no_aug_is_original(self):
        rows = [self.make_sample(f"s-{i:03d}") for i in range(4)]
        self.make_splits(rows, train=2, val=1, test=1)

        baseline = GalaxySegmentationDataset(
            "train", repo_root=self.root, augmentation_strategy="no_aug", augmentation_seed=42
        )[0]
        first = GalaxySegmentationDataset(
            "train", repo_root=self.root, augmentation_strategy="hflip", augmentation_seed=42
        )[0]
        second = GalaxySegmentationDataset(
            "train", repo_root=self.root, augmentation_strategy="hflip", augmentation_seed=42
        )[0]
        self.assertTrue(torch.equal(first["image"], second["image"]))
        self.assertTrue(torch.equal(first["mask"], second["mask"]))
        self.assertTrue(torch.equal(first["valid_mask"], second["valid_mask"]))

        flipped = torch.flip(baseline["image"], dims=[-1])
        mask_flipped = torch.flip(baseline["mask"], dims=[-1])
        if not torch.equal(first["image"], baseline["image"]):
            self.assertTrue(torch.equal(first["image"], flipped))
            self.assertTrue(torch.equal(first["mask"], mask_flipped))

    def test_validation_and_test_never_receive_augmented_data(self):
        rows = [self.make_sample(f"s-{i:03d}") for i in range(4)]
        self.make_splits(rows, train=2, val=1, test=1)
        for split in ("val", "test"):
            augmented = GalaxySegmentationDataset(
                split,
                repo_root=self.root,
                augmentation_strategy="combined",
                augmentation_seed=42,
            )[0]
            plain = GalaxySegmentationDataset(
                split,
                repo_root=self.root,
                augmentation_strategy="no_aug",
                augmentation_seed=42,
            )[0]
            self.assertTrue(torch.equal(augmented["image"], plain["image"]))
            self.assertTrue(torch.equal(augmented["mask"], plain["mask"]))
            self.assertTrue(torch.equal(augmented["valid_mask"], plain["valid_mask"]))

    def test_reads_only_assigned_split_and_preserves_contract(self):
        rows = [self.make_sample(f"s-{i:03d}") for i in range(4)]
        self.make_splits(rows, train=2, val=1, test=1)

        ds = GalaxySegmentationDataset("train", repo_root=self.root)
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.sample_ids, ["s-000", "s-001"])

        item = ds[0]
        self.assertEqual(tuple(item["image"].shape), (5, 208, 208))
        self.assertEqual(item["image"].dtype, torch.float32)
        self.assertEqual(tuple(item["mask"].shape), (208, 208))
        self.assertEqual(item["mask"].dtype, torch.int64)
        self.assertEqual(tuple(item["valid_mask"].shape), (208, 208))
        self.assertEqual(item["valid_mask"].dtype, torch.bool)
        self.assertEqual(item["sample_id"], "s-000")
        self.assertEqual(item["band_indices"], [0, 1, 2, 3, 4])
        self.assertEqual(item["band_names"], ["g", "r", "i", "z", "y"])
        self.assertEqual(item["original_shape"], (208, 208))
        self.assertEqual(item["prepared_shape"], (208, 208))
        self.assertEqual(item["split"], "train")
        self.assertTrue(torch.isfinite(item["image"]).all())

        unique = set(item["mask"].unique().tolist())
        self.assertTrue(unique.issubset({0, 1, 2, 3, 255}))
        self.assertIn(255, unique)

    def test_explicit_band_selection_preserves_order(self):
        rows = [self.make_sample("s-001")]
        self.make_splits(rows, train=1, val=0, test=0)
        _write_csv(self.meta / "val.csv", [])
        _write_csv(self.meta / "test.csv", [])
        # empty val/test not allowed by loader; create minimal valid files
        rows2 = [self.make_sample("s-002"), self.make_sample("s-003")]
        all_rows = rows + rows2
        self.make_splits(all_rows, train=1, val=1, test=1)

        ds = GalaxySegmentationDataset(
            "train", repo_root=self.root, band_indices=[3, 1, 4]
        )
        item = ds[0]
        self.assertEqual(tuple(item["image"].shape), (3, 208, 208))
        self.assertEqual(item["band_indices"], [3, 1, 4])
        self.assertEqual(item["band_names"], ["z", "r", "y"])

    def test_nan_pixels_become_invalid_and_finite(self):
        rows = [self.make_sample("s-nan")]
        self.make_splits(rows, train=1, val=0, test=0)
        # fix empty split files
        extra = [self.make_sample("s-v"), self.make_sample("s-t")]
        self.make_splits(rows + extra, train=1, val=1, test=1)

        # inject NaN into g band
        img_path = self.root / rows[0]["image_path"]
        with fits.open(img_path, mode="update") as hdul:
            data = hdul[0].data.copy()
            data[0, 0] = np.nan
            hdul[0].data = data
            hdul.flush()

        ds = GalaxySegmentationDataset("train", repo_root=self.root)
        item = ds[0]
        self.assertTrue(torch.isfinite(item["image"]).all())
        self.assertFalse(bool(item["valid_mask"][0, 0]))
        self.assertTrue(bool(item["valid_mask"][1, 1]))

    def test_no_input_mutation(self):
        rows = [self.make_sample("s-mut")]
        extra = [self.make_sample("s-v"), self.make_sample("s-t")]
        self.make_splits(rows + extra, train=1, val=1, test=1)
        ds = GalaxySegmentationDataset("train", repo_root=self.root)
        item = ds[0]
        img_before = item["image"].clone()
        mask_before = item["mask"].clone()
        item["image"].add_(999.0)
        item["mask"].fill_(0)
        item2 = ds[0]
        self.assertTrue(torch.equal(item2["mask"], mask_before))
        self.assertTrue(torch.equal(item2["image"], img_before))

    def test_missing_file_raises_clear_error(self):
        rows = [self.make_sample("s-miss")]
        extra = [self.make_sample("s-v"), self.make_sample("s-t")]
        self.make_splits(rows + extra, train=1, val=1, test=1)
        (self.root / rows[0]["image_path"]).unlink()
        ds = GalaxySegmentationDataset("train", repo_root=self.root, validate_paths=False)
        with self.assertRaises(RuntimeError) as ctx:
            _ = ds[0]
        self.assertIn("s-miss", str(ctx.exception))
        self.assertIn("imagedata_s-miss.fits", str(ctx.exception))

    def test_split_isolation_and_no_overlap(self):
        rows = [self.make_sample(f"s-{i:03d}") for i in range(5)]
        self.make_splits(rows, train=3, val=1, test=1)
        train = GalaxySegmentationDataset("train", repo_root=self.root)
        val = GalaxySegmentationDataset("val", repo_root=self.root)
        test = GalaxySegmentationDataset("test", repo_root=self.root)
        self.assertEqual(set(train.sample_ids).isdisjoint(val.sample_ids), True)
        self.assertEqual(set(train.sample_ids).isdisjoint(test.sample_ids), True)
        self.assertEqual(set(val.sample_ids).isdisjoint(test.sample_ids), True)

    def test_manifest_mismatch_rejected(self):
        rows = [self.make_sample("s-a"), self.make_sample("s-b"), self.make_sample("s-c")]
        self.make_splits(rows, train=1, val=1, test=1)
        # corrupt manifest path for sample
        manifest_rows = list(csv.DictReader(open(self.meta / "manifest.csv", encoding="utf-8", newline="")))
        manifest_rows[0]["mask_path"] = "dataset/raw/mask_wrong.fits"
        _write_csv(self.meta / "manifest.csv", manifest_rows)
        with self.assertRaises(DatasetContractError):
            GalaxySegmentationDataset("train", repo_root=self.root)

    def test_rejects_unknown_split(self):
        with self.assertRaises(DatasetContractError):
            GalaxySegmentationDataset("dev", repo_root=self.root)

    def test_collate_batches_metadata(self):
        rows = [self.make_sample("s-a"), self.make_sample("s-b"), self.make_sample("s-c")]
        self.make_splits(rows, train=2, val=1, test=0)
        # need test split non-empty
        rows2 = rows + [self.make_sample("s-d")]
        self.make_splits(rows2, train=2, val=1, test=1)
        ds = GalaxySegmentationDataset("train", repo_root=self.root)
        batch = collate_galaxy_batch([ds[0], ds[1]])
        self.assertEqual(tuple(batch["image"].shape), (2, 5, 208, 208))
        self.assertEqual(tuple(batch["mask"].shape), (2, 208, 208))
        self.assertEqual(tuple(batch["valid_mask"].shape), (2, 208, 208))
        self.assertEqual(batch["sample_id"], ["s-a", "s-b"])
        self.assertEqual(len(batch["band_indices"]), 2)


if __name__ == "__main__":
    unittest.main()
