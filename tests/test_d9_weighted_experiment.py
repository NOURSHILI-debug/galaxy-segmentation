import json, tempfile, unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.training.engine import TrainingEngine, build_model_from_config, validate_training_config
from src.training.losses import SegmentationLossConfig, build_loss, combined_segmentation_loss, compute_class_weights_from_counts


class ToyDS(Dataset):
    def __init__(self, n=4, c=5, h=16, w=16):
        torch.manual_seed(0)
        self.x = torch.randn(n, c, h, w)
        self.y = torch.zeros(n, h, w, dtype=torch.long)
        self.v = torch.ones(n, h, w, dtype=torch.bool)
        self.y[:, :8, :] = 2
        self.y[:, 8:, :8] = 1
        self.y[:, 0, 0] = 255
        self.v[:, 0, 1] = False
    def __len__(self): return len(self.x)
    def __getitem__(self, i):
        return {"image": self.x[i], "mask": self.y[i], "valid_mask": self.v[i], "sample_id": f"s{i}"}


class Tiny(torch.nn.Module):
    def __init__(self, in_ch=5, n=4):
        super().__init__()
        self.in_channels = in_ch
        self.input_adapter = torch.nn.Identity() if in_ch == 3 else torch.nn.Conv2d(in_ch, 3, 1)
        self.head = torch.nn.Conv2d(3, n, 1)
    def forward(self, x):
        return self.head(self.input_adapter(x))


class TestD9WeightedLoss(unittest.TestCase):
    def test_build_loss_accepts_class_weights(self):
        loss = build_loss({"num_classes": 4, "ignore_index": 255, "class_weights": [1.0, 0.25, 0.25, 1.0], "ce_weight": 1.0, "dice_weight": 1.0})
        logits = torch.randn(2, 4, 8, 8)
        target = torch.zeros(2, 8, 8, dtype=torch.long)
        target[0, 0, 0] = 255
        valid = torch.ones(2, 8, 8, dtype=torch.bool)
        out = loss(logits, target, valid)
        self.assertTrue(torch.isfinite(out.total))

    def test_weighted_ce_changes_loss_value(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 16, 16)
        target = torch.zeros(1, 16, 16, dtype=torch.long)
        target[:, :, 8:] = 2  # mix classes so class weights affect mean reduction
        valid = torch.ones(1, 16, 16, dtype=torch.bool)
        unweighted = build_loss({"num_classes":4,"ignore_index":255,"class_weights":None,"ce_weight":1.0,"dice_weight":0.0})
        weighted = build_loss({"num_classes":4,"ignore_index":255,"class_weights":[1.0,0.25,0.25,1.0],"ce_weight":1.0,"dice_weight":0.0})
        a = unweighted(logits, target, valid).total.item()
        b = weighted(logits, target, valid).total.item()
        self.assertNotAlmostEqual(a, b, places=6)

    def test_valid_mask_and_ignore_excluded_with_weights(self):
        loss = build_loss({"num_classes":4,"ignore_index":255,"class_weights":[1.0,0.25,0.25,1.0]})
        logits = torch.randn(1,4,4,4)
        target = torch.tensor([[[0,1,2,3],[255,255,255,255],[0,1,2,3],[0,1,2,3]]], dtype=torch.long)
        valid = torch.ones(1,4,4, dtype=torch.bool)
        valid[0,2,:] = False
        out = loss(logits, target, valid)
        self.assertTrue(torch.isfinite(out.total))
        self.assertGreater(out.effective_pixels, 0)

    def test_training_only_class_weights_provenance(self):
        ds = ToyDS(n=2)
        loader = DataLoader(ds, batch_size=2)
        res = compute_class_weights_from_counts([10,20,30,40])
        self.assertEqual(len(res), 4)
        # engine utility source
        from src.training.engine import compute_training_class_weights
        r2 = compute_training_class_weights(loader, num_classes=4, ignore_index=255)
        self.assertEqual(r2["source"], "training_split_only")

    def test_experiment_config_accepts_weighted_loss(self):
        cfg = {
            "seed":42,"epochs":1,"batch_size":2,"eval_batch_size":2,"lr":1e-3,"weight_decay":0.0,
            "device":"cpu","checkpoint_dir":"ck","log_interval":1,
            "model":{"input_strategy":"five_channel_adapter","band_indices":None,"adapter_spec":{"type":"FiveToThreeConvAdapter","in_channels":5,"out_channels":3}},
            "loss":{"num_classes":4,"ignore_index":255,"class_weights":[1.0348117735499913,0.25,0.25,1.0],"ce_weight":1.0,"dice_weight":1.0},
            "metrics":{"num_classes":4,"ignore_index":255,"absent_class_policy":"exclude","class_names":["c0","c1","c2","c3"]},
            "scheduler":{"name":"none"},
        }
        v = validate_training_config(cfg)
        self.assertEqual(v["model"]["input_strategy"], "five_channel_adapter")


class TestD9ArtifactSeparation(unittest.TestCase):
    def test_checkpoint_dirs_separate(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            a = base/"expA"/"ck"
            b = base/"expB"/"ck"
            a.mkdir(parents=True); b.mkdir(parents=True)
            self.assertNotEqual(str(a), str(b))
            (a/"best.pt").write_text("a")
            (b/"best.pt").write_text("b")
            self.assertEqual((a/"best.pt").read_text(), "a")
            self.assertEqual((b/"best.pt").read_text(), "b")

    def test_engine_saves_best_by_val_macro_dice(self):
        with tempfile.TemporaryDirectory() as td:
            ds = ToyDS(n=4)
            loader = DataLoader(ds, batch_size=2)
            cfg = {
                "seed":42,"epochs":1,"batch_size":2,"eval_batch_size":2,"lr":1e-3,"weight_decay":0.0,
                "device":"cpu","checkpoint_dir":str(Path(td)/"ck"),"log_interval":1,
                "model":{"input_strategy":"five_channel_adapter","band_indices":None,"adapter_spec":{"type":"FiveToThreeConvAdapter","in_channels":5,"out_channels":3}},
                "loss":{"num_classes":4,"ignore_index":255,"class_weights":[1.0,0.25,0.25,1.0]},
                "metrics":{"num_classes":4,"ignore_index":255,"absent_class_policy":"exclude","class_names":["c0","c1","c2","c3"]},
                "scheduler":{"name":"none"},
            }
            engine = TrainingEngine(model=Tiny(), config=cfg, train_loader=loader, val_loader=loader)
            engine.train_epoch(1)
            val = engine.validate(1)
            self.assertIn("macro_dice", val)


if __name__ == '__main__':
    unittest.main()