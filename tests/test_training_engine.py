import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.evaluation.metrics import SegmentationMetrics
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.engine import (
    TrainingConfigError,
    TrainingEngine,
    build_optimizer,
    build_scheduler,
    compute_training_class_weights,
    validate_training_config,
)
from src.training.losses import build_loss
from src.training.reproducibility import seed_everything


class ToySegDataset(Dataset):
    def __init__(self, n=4, c=3, h=16, w=16, all_ignore=False):
        self.n = n
        torch.manual_seed(0)
        self.images = torch.randn(n, c, h, w)
        self.masks = torch.zeros(n, h, w, dtype=torch.long)
        self.valid = torch.ones(n, h, w, dtype=torch.bool)
        if not all_ignore:
            self.masks[:, : h // 2, :] = 1
            self.masks[:, :, w // 2 :] = 2
            self.masks[0, 0, 0] = 255
        else:
            self.masks.fill_(255)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "image": self.images[idx],
            "mask": self.masks[idx],
            "valid_mask": self.valid[idx],
            "sample_id": f"s{idx}",
        }


class TinyModel(torch.nn.Module):
    def __init__(self, in_ch=3, num_classes=4):
        super().__init__()
        self.net = torch.nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def forward(self, x):
        return self.net(x)


def base_config(tmpdir):
    return {
        "seed": 42,
        "epochs": 1,
        "batch_size": 2,
        "eval_batch_size": 2,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "grad_clip_norm": 1.0,
        "amp": False,
        "patience": 2,
        "min_delta": 0.0,
        "device": "cpu",
        "checkpoint_dir": str(Path(tmpdir) / "ckpts"),
        "model": {"input_strategy": "three_band_selected", "band_indices": [1, 2, 3]},
        "loss": {"num_classes": 4, "ignore_index": 255},
        "metrics": {"num_classes": 4, "ignore_index": 255, "absent_class_policy": "exclude", "class_names": ["c0", "c1", "c2", "c3"]},
        "scheduler": {"name": "reduce_on_plateau", "mode": "max", "factor": 0.5, "patience": 1, "min_lr": 1e-6},
    }


class TestConfigValidation(unittest.TestCase):
    def test_valid_config(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = validate_training_config(base_config(td))
            self.assertEqual(cfg["seed"], 42)
            self.assertEqual(cfg["augmentation"], "no_aug")
            self.assertEqual(cfg["sampling"]["strategy"], "uniform")

    def test_supported_sampling_strategies(self):
        with tempfile.TemporaryDirectory() as td:
            for strategy in ("uniform", "bar_presence", "weighted"):
                cfg = base_config(td)
                cfg["sampling"] = {
                    "strategy": strategy,
                    "strength": 2.0,
                    "seed": 42,
                    "per_class_weights": [1.0, 3.0, 1.0, 1.0],
                }
                normalized = validate_training_config(cfg)
                self.assertEqual(normalized["sampling"]["strategy"], strategy)

    def test_invalid_sampling_config(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["sampling"] = {"strategy": "unknown"}
            with self.assertRaises(TrainingConfigError):
                validate_training_config(cfg)

    def test_supported_augmentation_strategies(self):
        with tempfile.TemporaryDirectory() as td:
            for strategy in ("no_aug", "hflip", "vflip", "rotate90", "combined"):
                cfg = base_config(td)
                cfg["augmentation"] = strategy
                self.assertEqual(validate_training_config(cfg)["augmentation"], strategy)

    def test_invalid_augmentation_strategy(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["augmentation"] = "unknown"
            with self.assertRaises(TrainingConfigError):
                validate_training_config(cfg)

    def test_invalid_lr(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["lr"] = -1
            with self.assertRaises(TrainingConfigError):
                validate_training_config(cfg)

    def test_missing_input_strategy(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["model"] = {}
            with self.assertRaises(TrainingConfigError):
                validate_training_config(cfg)

    def test_invalid_batch_size(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["batch_size"] = 0
            with self.assertRaises(TrainingConfigError):
                validate_training_config(cfg)


class TestEngine(unittest.TestCase):
    def test_train_and_validate_one_epoch(self):
        with tempfile.TemporaryDirectory() as td:
            ds = ToySegDataset(n=4)
            loader = DataLoader(ds, batch_size=2)
            cfg = base_config(td)
            model = TinyModel()
            engine = TrainingEngine(model=model, config=cfg, train_loader=loader, val_loader=loader)
            train_stats = engine.train_epoch(1)
            val_stats = engine.validate(1)
            self.assertTrue(math_is_finite(train_stats["loss"]))
            self.assertTrue(math_is_finite(val_stats["loss"]))
            self.assertIn("macro_dice", val_stats["metrics"])
            self.assertIsNotNone(val_stats["macro_dice"])

    def test_optimizer_updates_parameters(self):
        with tempfile.TemporaryDirectory() as td:
            ds = ToySegDataset(n=2)
            loader = DataLoader(ds, batch_size=2)
            cfg = base_config(td)
            model = TinyModel()
            before = [p.detach().clone() for p in model.parameters()]
            engine = TrainingEngine(model=model, config=cfg, train_loader=loader, val_loader=loader)
            engine.train_epoch(1)
            after = list(model.parameters())
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, after)))

    def test_valid_mask_and_ignore_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            ds = ToySegDataset(n=2)
            ds.valid[0, :, :] = False
            ds.masks[1, :, :] = 255
            loader = DataLoader(ds, batch_size=2)
            cfg = base_config(td)
            cfg["loss"]["all_invalid_loss"] = "zero"
            engine = TrainingEngine(model=TinyModel(), config=cfg, train_loader=loader, val_loader=loader)
            stats = engine.train_epoch(1)
            self.assertTrue(math_is_finite(stats["loss"]))

    def test_non_finite_loss_detection(self):
        class BadModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x):
                return torch.full((x.shape[0], 4, x.shape[2], x.shape[3]), float("nan"), device=x.device) + self.dummy
        with tempfile.TemporaryDirectory() as td:
            ds = ToySegDataset(n=2)
            loader = DataLoader(ds, batch_size=2)
            cfg = base_config(td)
            engine = TrainingEngine(model=BadModel(), config=cfg, train_loader=loader, val_loader=loader)
            with self.assertRaises((RuntimeError, ValueError)):
                engine.train_epoch(1)


class TestCheckpointRepro(unittest.TestCase):
    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            model = TinyModel()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            path = Path(td) / "ckpt.pt"
            save_checkpoint(path, model=model, optimizer=opt, scheduler=None, epoch=3, best_val_macro_dice=0.5, config={"a": 1})
            model2 = TinyModel()
            opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
            payload = load_checkpoint(path, model=model2, optimizer=opt2, map_location="cpu")
            self.assertEqual(payload["epoch"], 3)
            for p1, p2 in zip(model.parameters(), model2.parameters()):
                self.assertTrue(torch.equal(p1, p2))

    def test_seed_everything_repeatable(self):
        a = seed_everything(42)
        t1 = torch.randn(3)
        seed_everything(42)
        t2 = torch.randn(3)
        self.assertEqual(a["seed"], 42)
        self.assertTrue(torch.equal(t1, t2))

    def test_compute_training_class_weights(self):
        ds = ToySegDataset(n=2)
        loader = DataLoader(ds, batch_size=2)
        res = compute_training_class_weights(loader, num_classes=4)
        self.assertEqual(res["source"], "training_split_only")
        self.assertEqual(len(res["counts"]), 4)
        self.assertEqual(len(res["weights"]), 4)
        self.assertGreater(res["effective_pixels"], 0)


def math_is_finite(x):
    return x == x and abs(x) != float("inf")


class TestD8InputStrategy(unittest.TestCase):
    def test_unresolved_rejected_by_engine_init(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["model"]["input_strategy"] = "unresolved"
            with self.assertRaises(TrainingConfigError):
                TrainingEngine(model=TinyModel(in_ch=3), config=cfg, train_loader=DataLoader(ToySegDataset()), val_loader=DataLoader(ToySegDataset()))

    def test_five_channel_adapter_requires_spec(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["model"]["input_strategy"] = "five_channel_adapter"
            cfg["model"]["adapter_spec"] = None
            with self.assertRaises(TrainingConfigError):
                validate_training_config(cfg)

    def test_five_channel_adapter_engine_requires_non_identity_adapter(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["model"]["input_strategy"] = "five_channel_adapter"
            cfg["model"]["adapter_spec"] = {"type": "FiveToThreeConvAdapter", "in_channels": 5, "out_channels": 3}
            model = TinyModel(in_ch=5)
            model.in_channels = 5
            model.input_adapter = torch.nn.Identity()
            with self.assertRaises(TrainingConfigError):
                TrainingEngine(model=model, config=cfg, train_loader=DataLoader(ToySegDataset(c=5)), val_loader=DataLoader(ToySegDataset(c=5)))

    def test_three_band_selected_requires_band_indices(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            cfg["model"]["input_strategy"] = "three_band_selected"
            cfg["model"]["band_indices"] = [0, 1]
            with self.assertRaises(TrainingConfigError):
                validate_training_config(cfg)

    def test_adapter_gradient_flow(self):
        from src.models.input_adapter import FiveToThreeConvAdapter
        adapter = FiveToThreeConvAdapter()
        x = torch.randn(2, 5, 16, 16, requires_grad=True)
        y = adapter(x)
        loss = y.mean()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(any(p.grad is not None for p in adapter.parameters()))
        self.assertEqual(tuple(y.shape), (2, 3, 16, 16))

    def test_compute_training_class_weights_excludes_invalid_and_ignore(self):
        ds = ToySegDataset(n=1)
        ds.masks[0].fill_(255)
        ds.masks[0, 0, 0] = 1
        ds.masks[0, 0, 1] = 2
        ds.valid[0, 0, 1] = False
        loader = DataLoader(ds, batch_size=1)
        res = compute_training_class_weights(loader, num_classes=4, ignore_index=255)
        self.assertEqual(res["counts"], [0, 1, 0, 0])
        self.assertEqual(res["effective_pixels"], 1)

    def test_train_val_pass_valid_mask(self):
        class ProbeLoss(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.last_valid = None
            def forward(self, logits, target, valid_mask=None):
                self.last_valid = valid_mask
                return torch.tensor(0.0, requires_grad=True)
        with tempfile.TemporaryDirectory() as td:
            ds = ToySegDataset(n=2)
            loader = DataLoader(ds, batch_size=2)
            cfg = base_config(td)
            model = TinyModel()
            engine = TrainingEngine(model=model, config=cfg, train_loader=loader, val_loader=loader, loss_fn=ProbeLoss())
            engine.train_epoch(1)
            self.assertIsNotNone(engine.loss_fn.last_valid)
            engine.validate(1)
            self.assertIsNotNone(engine.loss_fn.last_valid)


if __name__ == "__main__":
    unittest.main()
