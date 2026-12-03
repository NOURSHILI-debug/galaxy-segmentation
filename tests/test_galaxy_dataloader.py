"""D5 tests for DataLoader integration and SegFormer compatibility."""

from __future__ import annotations

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from torch.utils.data import DataLoader
from torch.utils.data import WeightedRandomSampler

from src.data.dataloader import (
    build_dataloader,
    build_dataloaders,
    compute_training_sample_weights,
)
from src.data.dataset_index import MANIFEST_COLUMNS
from src.data.segmentation_dataset import GalaxySegmentationDataset, collate_galaxy_batch
from src.models.segformer import SegFormerForSegmentation


def _write_image(path: Path, *, height: int = 208, width: int = 208, fill: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdus = [fits.PrimaryHDU(np.full((height, width), fill, dtype=np.float32))]
    for band in range(1, 5):
        hdus.append(fits.ImageHDU(np.full((height, width), fill + band, dtype=np.float32)))
    fits.HDUList(hdus).writeto(path, overwrite=True)


def _write_mask(path: Path, *, height: int = 208, width: int = 208) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((height, width), dtype=np.float64)
    mask[:16, :16] = 1
    mask[16:32, :16] = 2
    mask[:16, 16:32] = 3
    mask[16:24, 16:24] = 4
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
        self.tmp = tempfile.mkdtemp(prefix="d5_dl_")
        self.root = Path(self.tmp)
        (self.root / "dataset/raw").mkdir(parents=True)
        (self.root / "dataset/metadata").mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_rows(self, n: int, prefix: str = "s") -> list[dict]:
        rows = []
        for i in range(n):
            sid = f"{prefix}-{i:03d}"
            image_rel = f"dataset/raw/imagedata_{sid}.fits"
            mask_rel = f"dataset/raw/mask_{sid}.fits"
            _write_image(self.root / image_rel)
            _write_mask(self.root / mask_rel)
            rows.append(
                {
                    "sample_id": sid,
                    "image_path": image_rel,
                    "mask_path": mask_rel,
                    "height": 208,
                    "width": 208,
                }
            )
        return rows

    def write_splits(self, rows: list[dict], train: int, val: int, test: int):
        splits = {
            "train": rows[:train],
            "val": rows[train : train + val],
            "test": rows[train + val : train + val + test],
        }
        for name, split_rows in splits.items():
            _write_csv(self.root / f"dataset/metadata/{name}.csv", split_rows)
        _write_csv(self.root / "dataset/metadata/manifest.csv", rows)
        return splits


class TestDataLoaderIntegration(_TempRepo):
    def test_uniform_is_default_and_val_test_are_sequential_unweighted(self):
        rows = self.make_rows(6)
        self.write_splits(rows, train=4, val=1, test=1)
        train = build_dataloader("train", repo_root=self.root)
        val = build_dataloader(
            "val", repo_root=self.root, sampling_strategy="bar_presence",
            bar_presence_strength=5.0,
        )
        test = build_dataloader(
            "test", repo_root=self.root, sampling_strategy="weighted",
            per_class_sample_weights=[1.0, 4.0, 1.0, 1.0],
        )
        self.assertIsInstance(train.sampler, torch.utils.data.RandomSampler)
        self.assertEqual(train.sampling_metadata["strategy"], "uniform")
        self.assertIsInstance(val.sampler, torch.utils.data.SequentialSampler)
        self.assertIsInstance(test.sampler, torch.utils.data.SequentialSampler)

    def test_bar_presence_increases_bar_selection_probability(self):
        rows = self.make_rows(10)
        self.write_splits(rows, train=8, val=1, test=1)
        train_ds = GalaxySegmentationDataset(
            "train", repo_root=self.root, validate_paths=True,
        )
        metadata = compute_training_sample_weights(
            train_ds,
            strategy="bar_presence",
            bar_presence_strength=4.0,
        )
        self.assertTrue(metadata["training_only"])
        self.assertEqual(metadata["split"], "train")
        self.assertGreater(metadata["bar_present_fraction"], 0.0)
        self.assertTrue(all(w >= 1.0 for w in metadata["weights"]))
        self.assertTrue(max(metadata["weights"]) > 1.0)
        self.assertEqual(len(metadata["pixel_counts"]), 4)
        self.assertEqual(len(metadata["image_presence_counts"]), 4)

        loader = build_dataloader(
            "train",
            repo_root=self.root,
            batch_size=1,
            shuffle=True,
            sampling_strategy="bar_presence",
            sampling_seed=123,
            bar_presence_strength=4.0,
        )
        self.assertIsInstance(loader.sampler, WeightedRandomSampler)
        ids = [batch["sample_id"][0] for batch in loader]
        self.assertEqual(len(ids), 8)
        self.assertEqual(sorted(ids), sorted([row["sample_id"] for row in rows[:8]]))

    def test_weighted_sampling_uses_training_only_statistics(self):
        rows = self.make_rows(8)
        self.write_splits(rows, train=6, val=1, test=1)
        train_ds = GalaxySegmentationDataset("train", repo_root=self.root)
        metadata = compute_training_sample_weights(
            train_ds,
            strategy="weighted",
            per_class_sample_weights=[1.0, 3.0, 1.0, 1.0],
        )
        weights = torch.tensor(metadata["weights"], dtype=torch.float64)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue((weights >= 0).all())
        self.assertGreater(float(weights.sum()), 0.0)
        self.assertEqual(metadata["n_samples"], 6)
        self.assertTrue(metadata["training_only"])

    def test_sampling_fixed_seed_is_reproducible_and_epochs_differ(self):
        rows = self.make_rows(12)
        self.write_splits(rows, train=10, val=1, test=1)
        loader1 = build_dataloader(
            "train", repo_root=self.root, batch_size=2, shuffle=True,
            sampling_strategy="bar_presence", sampling_seed=2026,
            bar_presence_strength=2.0,
        )
        loader2 = build_dataloader(
            "train", repo_root=self.root, batch_size=2, shuffle=True,
            sampling_strategy="bar_presence", sampling_seed=2026,
            bar_presence_strength=2.0,
        )
        epoch1 = [sid for batch in loader1 for sid in batch["sample_id"]]
        epoch1_again = [sid for batch in loader2 for sid in batch["sample_id"]]
        epoch1_second_pass = [sid for batch in loader1 for sid in batch["sample_id"]]
        self.assertEqual(epoch1, epoch1_again)
        self.assertEqual(sorted(epoch1), sorted([row["sample_id"] for row in rows[:10]]))
        self.assertNotEqual(epoch1, epoch1_second_pass)

    def test_augmented_train_and_unaugmented_val_test(self):
        rows = self.make_rows(6)
        self.write_splits(rows, train=4, val=1, test=1)

        train_loader = build_dataloader(
            "train",
            repo_root=self.root,
            batch_size=2,
            augmentation_strategy="hflip",
            augmentation_seed=42,
        )
        val_loader = build_dataloader(
            "val",
            repo_root=self.root,
            batch_size=1,
            augmentation_strategy="hflip",
            augmentation_seed=42,
        )
        train_batch = next(iter(train_loader))
        val_batch = next(iter(val_loader))
        self.assertEqual(tuple(train_batch["image"].shape), (2, 5, 208, 208))
        self.assertEqual(tuple(val_batch["image"].shape), (1, 5, 208, 208))
        self.assertEqual(train_batch["mask"].dtype, torch.int64)
        self.assertEqual(val_batch["mask"].dtype, torch.int64)
        self.assertEqual(train_batch["valid_mask"].dtype, torch.bool)

    def test_fixed_seed_with_two_workers_is_repeatable_and_safe(self):
        rows = self.make_rows(8)
        self.write_splits(rows, train=6, val=1, test=1)
        first = build_dataloader(
            "train",
            repo_root=self.root,
            batch_size=2,
            shuffle=True,
            num_workers=2,
            seed=123,
            augmentation_strategy="combined",
            augmentation_seed=123,
        )
        second = build_dataloader(
            "train",
            repo_root=self.root,
            batch_size=2,
            shuffle=True,
            num_workers=2,
            seed=123,
            augmentation_strategy="combined",
            augmentation_seed=123,
        )
        first_items = [(sid, img.clone(), mask.clone(), valid.clone()) for batch in first for sid, img, mask, valid in zip(batch["sample_id"], batch["image"], batch["mask"], batch["valid_mask"])]
        second_items = [(sid, img.clone(), mask.clone(), valid.clone()) for batch in second for sid, img, mask, valid in zip(batch["sample_id"], batch["image"], batch["mask"], batch["valid_mask"])]
        first_items.sort(key=lambda item: item[0])
        second_items.sort(key=lambda item: item[0])
        first_ids = [item[0] for item in first_items]
        second_ids = [item[0] for item in second_items]
        self.assertEqual(first_ids, second_ids)
        for left, right in zip(first_items, second_items):
            self.assertTrue(torch.equal(left[1], right[1]))
            self.assertTrue(torch.equal(left[2], right[2]))
            self.assertTrue(torch.equal(left[3], right[3]))
    def test_batch_shapes_counts_and_no_drop_last(self):
        rows = self.make_rows(5)
        self.write_splits(rows, train=3, val=1, test=1)
        loader = build_dataloader(
            "train", repo_root=self.root, batch_size=2, num_workers=0, drop_last=False
        )
        batches = list(loader)
        self.assertEqual(len(batches), 2)  # 3 samples, batch 2 -> 2 batches
        self.assertEqual(tuple(batches[0]["image"].shape), (2, 5, 208, 208))
        self.assertEqual(tuple(batches[0]["mask"].shape), (2, 208, 208))
        self.assertEqual(tuple(batches[0]["valid_mask"].shape), (2, 208, 208))
        self.assertEqual(tuple(batches[1]["image"].shape), (1, 5, 208, 208))
        self.assertEqual(len(batches[0]["sample_id"]), 2)
        self.assertEqual(len(batches[1]["sample_id"]), 1)

    def test_val_test_deterministic_order(self):
        rows = self.make_rows(4)
        self.write_splits(rows, train=2, val=1, test=1)
        val1 = build_dataloader("val", repo_root=self.root, batch_size=1, shuffle=False)
        val2 = build_dataloader("val", repo_root=self.root, batch_size=1, shuffle=False)
        ids1 = [b["sample_id"][0] for b in val1]
        ids2 = [b["sample_id"][0] for b in val2]
        self.assertEqual(ids1, ids2)
        self.assertEqual(ids1, ["s-002"])

    def test_train_shuffle_changes_order_with_different_seed(self):
        rows = self.make_rows(10)
        self.write_splits(rows, train=8, val=1, test=1)
        l1 = build_dataloader("train", repo_root=self.root, batch_size=1, shuffle=True, seed=1)
        l2 = build_dataloader("train", repo_root=self.root, batch_size=1, shuffle=True, seed=2)
        ids1 = [b["sample_id"][0] for b in l1]
        ids2 = [b["sample_id"][0] for b in l2]
        self.assertEqual(sorted(ids1), sorted(ids2))
        self.assertNotEqual(ids1, ids2)

    def test_build_dataloaders_defaults(self):
        rows = self.make_rows(6)
        self.write_splits(rows, train=4, val=1, test=1)
        loaders = build_dataloaders(repo_root=self.root, batch_size=2, eval_batch_size=1)
        self.assertEqual(set(loaders), {"train", "val", "test"})
        self.assertTrue(loaders["train"].dataset.split == "train")
        self.assertFalse(loaders["val"].dataset.split == "train")
        b = next(iter(loaders["val"]))
        self.assertEqual(tuple(b["image"].shape), (1, 5, 208, 208))

    def test_metadata_associated_with_correct_sample(self):
        rows = self.make_rows(3)
        self.write_splits(rows, train=2, val=1, test=0)
        rows2 = rows + self.make_rows(1, prefix="t")
        self.write_splits(rows2, train=2, val=1, test=1)
        ds = GalaxySegmentationDataset("train", repo_root=self.root)
        batch = collate_galaxy_batch([ds[1], ds[0]])
        self.assertEqual(batch["sample_id"], ["s-001", "s-000"])
        self.assertEqual(batch["image_path"][0], "dataset/raw/imagedata_s-001.fits")


class TestSegFormerCompatibility(_TempRepo):
    def test_uniform_bar_and_weighted_sampling_smoke_steps(self):
        rows = self.make_rows(4)
        self.write_splits(rows, train=2, val=1, test=1)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        adapter = torch.nn.Conv2d(5, 3, kernel_size=1, bias=True)
        model = SegFormerForSegmentation(
            pretrained=False,
            encoder_trainable=True,
            in_channels=5,
            input_adapter=adapter,
        ).to(device)
        from src.training.losses import build_loss

        loss_fn = build_loss({
            "num_classes": 4,
            "ignore_index": 255,
            "loss_type": "ce_dice",
            "ce_weight": 1.0,
            "dice_weight": 1.0,
            "all_invalid_loss": "error",
        })

        cases = (
            ("uniform", {}),
            ("bar_presence", {"bar_presence_strength": 2.0}),
            ("weighted", {"per_class_sample_weights": [1.0, 3.0, 1.0, 1.0]}),
        )
        for strategy, extra in cases:
            with self.subTest(strategy=strategy):
                loader = build_dataloader(
                    "train",
                    repo_root=self.root,
                    batch_size=1,
                    shuffle=True,
                    num_workers=0,
                    seed=42,
                    sampling_strategy=strategy,
                    sampling_seed=42,
                    augmentation_strategy="combined",
                    **extra,
                )
                batch = next(iter(loader))
                batch["image"] = batch["image"].to(device)
                batch["mask"] = batch["mask"].to(device)
                batch["valid_mask"] = batch["valid_mask"].to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch["image"])
                result = loss_fn(logits, batch["mask"], batch["valid_mask"])
                result.total.backward()
                optimizer.step()
                self.assertTrue(torch.isfinite(result.total))
                self.assertTrue(torch.isfinite(logits).all())

    def test_training_smoke_step_baseline_and_augmented(self):
        rows = self.make_rows(4)
        self.write_splits(rows, train=2, val=1, test=1)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        adapter = torch.nn.Conv2d(5, 3, kernel_size=1, bias=True)
        model = SegFormerForSegmentation(
            pretrained=False,
            encoder_trainable=True,
            in_channels=5,
            input_adapter=adapter,
        ).to(device)
        from src.training.losses import build_loss

        loss_fn = build_loss({
            "num_classes": 4,
            "ignore_index": 255,
            "loss_type": "ce_dice",
            "ce_weight": 1.0,
            "dice_weight": 1.0,
            "class_weights": [1.0, 0.25, 0.25, 1.0],
            "all_invalid_loss": "error",
        })
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        for strategy in ("no_aug", "combined"):
            loader = build_dataloader(
                "train",
                repo_root=self.root,
                batch_size=1,
                shuffle=False,
                num_workers=0,
                seed=42,
                augmentation_strategy=strategy,
                augmentation_seed=42,
            )
            batch = next(iter(loader))
            batch["image"] = batch["image"].to(device)
            batch["mask"] = batch["mask"].to(device)
            batch["valid_mask"] = batch["valid_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["image"])
            result = loss_fn(logits, batch["mask"], batch["valid_mask"])
            result.total.backward()
            optimizer.step()
            self.assertTrue(torch.isfinite(result.total))
            self.assertTrue(all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ))

    def test_native_208x208_forward_with_explicit_three_band_selection(self):
        rows = self.make_rows(2)
        self.write_splits(rows, train=1, val=1, test=0)
        rows2 = rows + self.make_rows(1, prefix="x")
        self.write_splits(rows2, train=1, val=1, test=1)

        # Explicit selection is test-only wiring, not a scientific band decision.
        ds = GalaxySegmentationDataset("train", repo_root=self.root, band_indices=[1, 2, 3])
        batch = collate_galaxy_batch([ds[0]])
        model = SegFormerForSegmentation(pretrained=False, encoder_trainable=False)
        model.eval()
        with torch.no_grad():
            logits = model(batch["image"])
        self.assertEqual(tuple(logits.shape), (1, 4, 208, 208))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(logits.dtype, torch.float32)

    def test_five_band_input_requires_explicit_adapter(self):
        rows = self.make_rows(2)
        self.write_splits(rows, train=1, val=1, test=0)
        rows2 = rows + self.make_rows(1, prefix="x")
        self.write_splits(rows2, train=1, val=1, test=1)
        ds = GalaxySegmentationDataset("train", repo_root=self.root)
        batch = collate_galaxy_batch([ds[0]])
        model = SegFormerForSegmentation(pretrained=False, encoder_trainable=False)
        model.eval()
        with self.assertRaises(ValueError):
            with torch.no_grad():
                model(batch["image"])

    def test_five_band_with_explicit_adapter_smoke(self):
        rows = self.make_rows(2)
        self.write_splits(rows, train=1, val=1, test=0)
        rows2 = rows + self.make_rows(1, prefix="x")
        self.write_splits(rows2, train=1, val=1, test=1)
        ds = GalaxySegmentationDataset("train", repo_root=self.root)
        batch = collate_galaxy_batch([ds[0]])

        adapter = torch.nn.Conv2d(5, 3, kernel_size=1, bias=False)
        model = SegFormerForSegmentation(
            pretrained=False, encoder_trainable=False, in_channels=5, input_adapter=adapter
        )
        model.eval()
        with torch.no_grad():
            logits = model(batch["image"])
        self.assertEqual(tuple(logits.shape), (1, 4, 208, 208))
        self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
