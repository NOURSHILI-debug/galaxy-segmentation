"""D6 metric tests - hand-computable, aggregation-safe."""

from __future__ import annotations

import unittest

import torch

from src.evaluation.metrics import (
    MetricConfigError,
    SegmentationMetricConfig,
    SegmentationMetrics,
    compute_confusion_matrix,
)


class TestConfusionMatrix(unittest.TestCase):
    def test_known_confusion_matrix(self):
        # GT:   [0,0,1,1]
        # Pred: [0,1,1,1]
        target = torch.tensor([[[0, 0, 1, 1]]], dtype=torch.long)
        pred = torch.tensor([[[0, 1, 1, 1]]], dtype=torch.long)
        cm = compute_confusion_matrix(pred, target, num_classes=2)
        self.assertEqual(cm.tolist(), [[1, 1], [0, 2]])

    def test_ignore_and_valid_mask_excluded(self):
        target = torch.tensor([[[0, 1, 255, 0]]], dtype=torch.long)
        pred = torch.tensor([[[0, 1, 1, 1]]], dtype=torch.long)
        valid = torch.tensor([[[True, True, True, False]]], dtype=torch.bool)
        cm = compute_confusion_matrix(pred, target, valid, num_classes=2)
        # effective: (0,0)=0->0, (0,1)=1->1 ; others excluded
        self.assertEqual(cm.tolist(), [[1, 0], [0, 1]])
        self.assertEqual(int(cm.sum().item()), 2)

    def test_invalid_target_rejected(self):
        target = torch.tensor([[[9]]], dtype=torch.long)
        pred = torch.tensor([[[0]]], dtype=torch.long)
        with self.assertRaises(MetricConfigError):
            compute_confusion_matrix(pred, target, num_classes=2)


class TestMetricValues(unittest.TestCase):
    def test_hand_computed_metrics(self):
        target = torch.tensor([[[0, 0, 1, 1]]], dtype=torch.long)
        pred = torch.tensor([[[0, 1, 1, 1]]], dtype=torch.long)
        m = SegmentationMetrics({"num_classes": 2, "absent_class_policy": "exclude", "class_names": ["a", "b"]})
        m.update(pred, target)
        r = m.compute()
        self.assertAlmostEqual(r["pixel_accuracy"], 0.75)
        self.assertAlmostEqual(r["per_class"]["a"]["precision"], 1.0)
        self.assertAlmostEqual(r["per_class"]["b"]["precision"], 2 / 3)
        self.assertAlmostEqual(r["per_class"]["a"]["recall"], 0.5)
        self.assertAlmostEqual(r["per_class"]["b"]["recall"], 1.0)
        self.assertAlmostEqual(r["per_class"]["a"]["iou"], 0.5)
        self.assertAlmostEqual(r["per_class"]["b"]["iou"], 2 / 3)
        self.assertAlmostEqual(r["per_class"]["a"]["dice"], 2 / 3)
        self.assertAlmostEqual(r["per_class"]["b"]["dice"], 0.8)
        self.assertAlmostEqual(r["per_class"]["a"]["f1"], 2 / 3)
        self.assertAlmostEqual(r["per_class"]["b"]["f1"], 0.8)
        self.assertAlmostEqual(r["macro_dice"], (2 / 3 + 0.8) / 2)

    def test_perfect_prediction(self):
        target = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long)
        pred = target.clone()
        m = SegmentationMetrics({"num_classes": 2, "class_names": ["a", "b"]})
        m.update(pred, target)
        r = m.compute()
        self.assertEqual(r["pixel_accuracy"], 1.0)
        self.assertEqual(r["macro_dice"], 1.0)
        self.assertEqual(r["macro_iou"], 1.0)

    def test_completely_wrong(self):
        target = torch.zeros((1, 2, 2), dtype=torch.long)
        pred = torch.ones((1, 2, 2), dtype=torch.long)
        m = SegmentationMetrics({"num_classes": 2, "class_names": ["a", "b"]})
        m.update(pred, target)
        r = m.compute()
        self.assertEqual(r["pixel_accuracy"], 0.0)
        self.assertEqual(r["per_class"]["a"]["recall"], 0.0)
        self.assertEqual(r["per_class"]["a"]["dice"], 0.0)

    def test_absent_class_exclude_vs_zero(self):
        # class 1 absent from GT, predicted once as FP
        # CM: [[3,1],[0,0]]; class a Dice=2*3/(6+1+0)=6/7; class b absent from GT
        target = torch.tensor([[[0, 0, 0, 0]]], dtype=torch.long)
        pred = torch.tensor([[[0, 0, 1, 0]]], dtype=torch.long)
        for policy, expected_macro in ("exclude", 6 / 7), ("zero", (6 / 7) / 2):
            m = SegmentationMetrics({"num_classes": 2, "absent_class_policy": policy, "class_names": ["a", "b"]})
            m.update(pred, target)
            r = m.compute()
            self.assertAlmostEqual(r["macro_dice"], expected_macro, places=6, msg=policy)
            if policy == "exclude":
                self.assertIsNone(r["per_class"]["b"]["dice"])
                self.assertIsNone(r["per_class"]["b"]["recall"])
                self.assertAlmostEqual(r["per_class"]["b"]["precision"], 0.0)
            else:
                self.assertEqual(r["per_class"]["b"]["dice"], 0.0)

    def test_multi_batch_accumulation(self):
        m = SegmentationMetrics({"num_classes": 2, "class_names": ["a", "b"]})
        m.update(torch.tensor([[[0, 1]]]), torch.tensor([[[0, 0]]]))
        m.update(torch.tensor([[[1, 1]]]), torch.tensor([[[1, 1]]]))
        r = m.compute()
        # total 4 px: (0,0)->TP0,(1,0)->FN0/FP1,(1,1)->TP1,(1,1)->TP1
        self.assertEqual(r["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(r["effective_pixels"], 4)
        self.assertEqual(r["batches"], 2)

    def test_reset(self):
        m = SegmentationMetrics({"num_classes": 2, "class_names": ["a", "b"]})
        m.update(torch.tensor([[[0]]]), torch.tensor([[[0]]]))
        m.reset()
        r = m.compute()
        self.assertEqual(r["effective_pixels"], 0)
        self.assertIsNone(r["pixel_accuracy"])

    def test_all_invalid_returns_explicit_empty(self):
        m = SegmentationMetrics({"num_classes": 2, "class_names": ["a", "b"]})
        target = torch.tensor([[[255, 255]]], dtype=torch.long)
        pred = torch.tensor([[[0, 1]]], dtype=torch.long)
        m.update(pred, target)
        r = m.compute()
        self.assertEqual(r["effective_pixels"], 0)
        self.assertIsNone(r["pixel_accuracy"])

    def test_from_logits(self):
        logits = torch.zeros(1, 2, 1, 2)
        logits[0, 1, 0, 1] = 5.0
        logits[0, 0, 0, 0] = 5.0
        target = torch.tensor([[[0, 1]]], dtype=torch.long)
        m = SegmentationMetrics({"num_classes": 2, "class_names": ["a", "b"]})
        m.update(logits, target, from_logits=True)
        self.assertEqual(m.compute()["pixel_accuracy"], 1.0)

    def test_prediction_outside_ignore_still_counted_as_fp(self):
        # invalid image pixel excluded, but prediction class on a valid GT pixel is counted
        target = torch.tensor([[[0, 255]]], dtype=torch.long)
        pred = torch.tensor([[[1, 0]]], dtype=torch.long)
        valid = torch.tensor([[[True, False]]], dtype=torch.bool)
        m = SegmentationMetrics({"num_classes": 2, "class_names": ["a", "b"]})
        m.update(pred, target, valid)
        r = m.compute()
        self.assertEqual(r["effective_pixels"], 1)
        self.assertEqual(r["per_class"]["a"]["fn"], 1)
        self.assertEqual(r["per_class"]["b"]["fp"], 1)
