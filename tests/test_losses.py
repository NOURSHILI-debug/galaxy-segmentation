"""D6 loss tests - hand-computable, ignore/valid-mask aware."""

from __future__ import annotations

import unittest

import torch

from src.training.losses import (
    LossConfigError,
    SegmentationLossConfig,
    build_loss,
    combined_segmentation_loss,
    compute_class_weights_from_counts,
    dice_loss,
    effective_valid_mask,
    ignore_aware_cross_entropy,
    focal_loss,
    tversky_loss,
)


class TestEffectiveMask(unittest.TestCase):
    def test_effective_mask_excludes_ignore_and_invalid(self):
        target = torch.tensor([[[0, 1, 255, 2]]], dtype=torch.long)
        valid = torch.tensor([[[True, True, True, False]]], dtype=torch.bool)
        eff = effective_valid_mask(target, valid, ignore_index=255)
        self.assertEqual(eff.tolist(), [[[True, True, False, False]]])


class TestCrossEntropy(unittest.TestCase):
    def test_ignore_aware_ce_matches_manual(self):
        # 2 classes, 2 pixels valid: target [0,1], logits favor correct class strongly
        logits = torch.tensor([[[[10.0, -10.0], [0.0, 0.0]], [[-10.0, 10.0], [0.0, 0.0]]]])
        target = torch.tensor([[[0, 1], [255, 0]]], dtype=torch.long)
        valid = torch.tensor([[[True, True], [True, False]]], dtype=torch.bool)
        loss = ignore_aware_cross_entropy(
            logits, target, valid, num_classes=2, ignore_index=255
        )
        # effective pixels: (0,0),(0,1) only - both perfect predictions
        self.assertLess(float(loss.item()), 1e-4)

    def test_all_invalid_raises_by_default(self):
        logits = torch.zeros(1, 4, 2, 2)
        target = torch.full((1, 2, 2), 255, dtype=torch.long)
        with self.assertRaises(LossConfigError):
            ignore_aware_cross_entropy(logits, target, num_classes=4)

    def test_all_invalid_zero_policy(self):
        logits = torch.zeros(1, 4, 2, 2, requires_grad=True)
        target = torch.full((1, 2, 2), 255, dtype=torch.long)
        loss = ignore_aware_cross_entropy(
            logits, target, num_classes=4, all_invalid="zero"
        )
        self.assertEqual(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_invalid_target_value_rejected(self):
        logits = torch.zeros(1, 4, 1, 1)
        target = torch.tensor([[[7]]], dtype=torch.long)
        with self.assertRaises(LossConfigError):
            ignore_aware_cross_entropy(logits, target, num_classes=4)

    def test_non_finite_logits_rejected(self):
        logits = torch.zeros(1, 4, 1, 1)
        logits[0, 0, 0, 0] = float("nan")
        target = torch.tensor([[[0]]], dtype=torch.long)
        with self.assertRaises(LossConfigError):
            ignore_aware_cross_entropy(logits, target, num_classes=4)

    def test_input_immutability(self):
        logits = torch.randn(1, 4, 2, 2)
        target = torch.tensor([[[0, 1], [2, 255]]], dtype=torch.long)
        valid = torch.tensor([[[True, True], [True, False]]])
        lb, tb, vb = logits.clone(), target.clone(), valid.clone()
        ignore_aware_cross_entropy(logits, target, valid, num_classes=4)
        self.assertTrue(torch.equal(logits, lb))
        self.assertTrue(torch.equal(target, tb))
        self.assertTrue(torch.equal(valid, vb))


class TestDiceLoss(unittest.TestCase):
    def test_perfect_prediction_low_loss(self):
        logits = torch.full((1, 2, 2, 2), -10.0)
        logits[0, 0, 0, 0] = 10.0
        logits[0, 1, 0, 1] = 10.0
        logits[0, 1, 1, 0] = 10.0
        logits[0, 0, 1, 1] = 10.0
        target = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long)
        loss = dice_loss(logits, target, num_classes=2)
        self.assertLess(float(loss.item()), 1e-3)

    def test_wrong_prediction_high_loss(self):
        logits = torch.full((1, 2, 2, 2), -10.0)
        logits[0, 1, :, :] = 10.0  # predict class 1 everywhere
        target = torch.zeros((1, 2, 2), dtype=torch.long)  # GT all class 0
        loss = dice_loss(logits, target, num_classes=2)
        self.assertGreater(float(loss.item()), 0.9)

    def test_absent_class_present_only(self):
        # class 1 absent in GT; perfect on class 0
        logits = torch.full((1, 2, 2, 1), -10.0)
        logits[0, 0, :, 0] = 10.0
        target = torch.zeros((1, 2, 1), dtype=torch.long)
        loss = dice_loss(logits, target, num_classes=2, present_only=True)
        self.assertLess(float(loss.item()), 1e-3)

    def test_ignore_and_invalid_excluded(self):
        # effective pixels: idx0 GT=0 pred=0 (correct), idx1 GT=1 pred=0 (wrong)
        # idx2 ignored (255), idx3 invalid (valid False)
        logits = torch.zeros(1, 2, 1, 4)
        logits[0, 0, 0, 0] = 10.0  # pred 0
        logits[0, 0, 0, 1] = 10.0  # pred 0, GT 1
        logits[0, 1, 0, 2] = 10.0  # ignored pixel
        logits[0, 1, 0, 3] = 10.0  # invalid pixel
        target = torch.tensor([[[0, 1, 255, 0]]], dtype=torch.long)
        valid = torch.tensor([[[True, True, True, False]]], dtype=torch.bool)
        loss = dice_loss(logits, target, valid, num_classes=2)
        # CM over effective: [[1,0],[1,0]]; Dice c0=2/3, c1=0 -> mean 1/3, loss 2/3
        self.assertAlmostEqual(float(loss.item()), 2 / 3, places=4)


class TestCombinedLoss(unittest.TestCase):
    def test_components_and_total(self):
        logits = torch.randn(1, 4, 4, 4)
        target = torch.randint(0, 4, (1, 4, 4))
        cfg = SegmentationLossConfig(num_classes=4, ce_weight=0.5, dice_weight=1.5)
        result = combined_segmentation_loss(logits, target, config=cfg)
        self.assertIn("ce", result.components)
        self.assertIn("dice", result.components)
        expected = 0.5 * result.components["ce"] + 1.5 * result.components["dice"]
        self.assertTrue(torch.allclose(result.total, expected, atol=1e-6))
        self.assertEqual(result.effective_pixels, 16)

    def test_invalid_config_rejected(self):
        with self.assertRaises(LossConfigError):
            SegmentationLossConfig(ce_weight=0.0, dice_weight=0.0)
        with self.assertRaises(LossConfigError):
            SegmentationLossConfig(dice_smooth=0.0)

    def test_gradient_propagates(self):
        logits = torch.randn(1, 4, 4, 4, requires_grad=True)
        target = torch.randint(0, 4, (1, 4, 4))
        result = build_loss({"num_classes": 4})(logits, target)
        result.total.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())


class TestClassWeights(unittest.TestCase):
    def test_inverse_frequency_weights(self):
        weights = compute_class_weights_from_counts([100, 10, 50, 0], num_classes=4, clip_max=4.0)
        self.assertEqual(len(weights), 4)
        self.assertEqual(weights[3], 4.0)  # absent class gets clip_max
        self.assertGreater(weights[1], weights[0])  # rarer class gets larger weight

    def test_rejects_all_zero(self):
        with self.assertRaises(LossConfigError):
            compute_class_weights_from_counts([0, 0, 0, 0], num_classes=4)


class TestHardenedFocalAndTversky(unittest.TestCase):
    def make_batch(self, batch=2, height=4, width=4, device="cpu"):
        torch.manual_seed(1234)
        logits = torch.randn(batch, 4, height, width, device=device, requires_grad=True)
        target = torch.tensor(
            [[0, 1, 2, 255] for _ in range(width)],
            dtype=torch.long,
            device=device,
        ).unsqueeze(0).repeat(batch, 1, 1)
        valid = torch.ones(batch, height, width, dtype=torch.bool, device=device)
        valid[:, :, 3] = False
        target[:, 1, 1] = 255
        return logits, target, valid

    def test_focal_and_tversky_accept_raw_ignore_targets_all_batch_sizes(self):
        for batch in (1, 2, 4):
            with self.subTest(batch=batch):
                logits, target, valid = self.make_batch(batch)
                for loss_fn in (
                    lambda: focal_loss(logits, target, valid),
                    lambda: tversky_loss(logits, target, valid),
                    lambda: build_loss({
                        "num_classes": 4,
                        "ignore_index": 255,
                        "loss_type": "focal_dice",
                    })(logits, target, valid).total,
                    lambda: build_loss({
                        "num_classes": 4,
                        "ignore_index": 255,
                        "loss_type": "tversky_ce",
                    })(logits, target, valid).total,
                ):
                    loss = loss_fn()
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward(retain_graph=True)
                    self.assertTrue(torch.isfinite(logits.grad).all())
                    logits.grad = None

    def test_focal_present_only_handles_missing_classes_and_batch_size(self):
        logits = torch.randn(4, 4, 3, 3, requires_grad=True)
        target = torch.zeros(4, 3, 3, dtype=torch.long)
        target[:, :, :] = 255
        target[0, :, :] = 0
        target[1, :, :] = 1
        target[2, :, :] = 2
        target[3, :, :] = 3
        loss = focal_loss(logits, target, present_only=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_tversky_present_only_and_absent_class_modes(self):
        logits = torch.randn(2, 4, 4, 4)
        target = torch.zeros(2, 4, 4, dtype=torch.long)
        target[0, :, :] = 0
        target[1, :, 2:] = 1
        target[1, :, :2] = 255
        present = tversky_loss(logits, target, present_only=True)
        all_classes = tversky_loss(logits, target, present_only=False)
        self.assertTrue(torch.isfinite(present))
        self.assertTrue(torch.isfinite(all_classes))

    def test_all_invalid_is_zero_and_has_zero_gradients(self):
        for loss_fn in (
            lambda x, y, v: focal_loss(x, y, v, all_invalid="zero"),
            lambda x, y, v: tversky_loss(x, y, v, all_invalid="zero"),
            lambda x, y, v: dice_loss(x, y, v, all_invalid="zero"),
            lambda x, y, v: build_loss({
                "loss_type": "combined",
                "all_invalid_loss": "zero",
            })(x, y, v).total,
        ):
            logits = torch.randn(2, 4, 3, 3, requires_grad=True)
            target = torch.full((2, 3, 3), 255, dtype=torch.long)
            valid = torch.ones(2, 3, 3, dtype=torch.bool)
            loss = loss_fn(logits, target, valid)
            loss.backward()
            self.assertEqual(float(loss.item()), 0.0)
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertTrue(torch.count_nonzero(logits.grad).item() == 0)

    def test_ignored_pixels_receive_exactly_zero_gradient(self):
        logits = torch.randn(2, 4, 4, 4, requires_grad=True)
        target = torch.tensor(
            [[[0, 1, 255, 255], [2, 3, 0, 1], [255, 255, 255, 255], [0, 1, 2, 3]]],
            dtype=torch.long,
        ).repeat(2, 1, 1)
        valid = torch.ones(2, 4, 4, dtype=torch.bool)

        for loss_fn in (
            lambda: focal_loss(logits, target, valid),
            lambda: tversky_loss(logits, target, valid),
            lambda: dice_loss(logits, target, valid),
            lambda: build_loss({
                "loss_type": "combined",
            })(logits, target, valid).total,
        ):
            logits.grad = None
            loss_fn().backward()
            ignored = target == 255
            ignored_logits = logits.grad[:, :, ignored[0]]
            self.assertTrue(torch.count_nonzero(ignored_logits).item() == 0)
            logits.grad = None

    def test_focal_gamma_changes_loss(self):
        logits = torch.randn(2, 4, 5, 5)
        target = torch.randint(0, 4, (2, 5, 5))
        low = focal_loss(logits, target, gamma=0.0)
        high = focal_loss(logits, target, gamma=4.0)
        self.assertTrue(torch.isfinite(low))
        self.assertTrue(torch.isfinite(high))
        self.assertFalse(torch.allclose(low, high))

    def test_tversky_alpha_beta_change_loss(self):
        logits = torch.randn(1, 4, 5, 5)
        target = torch.randint(0, 4, (1, 5, 5))
        balanced = tversky_loss(logits, target, alpha=0.5, beta=0.5)
        fn_weighted = tversky_loss(logits, target, alpha=0.2, beta=0.8)
        self.assertTrue(torch.isfinite(balanced))
        self.assertTrue(torch.isfinite(fn_weighted))
        self.assertFalse(torch.allclose(balanced, fn_weighted))

    def test_per_class_focal_alpha(self):
        logits = torch.randn(1, 4, 3, 3)
        target = torch.tensor([[[0, 0, 1], [1, 2, 2], [3, 3, 3]]])
        none = focal_loss(logits, target, alpha=None)
        tuple_alpha = focal_loss(logits, target, alpha=(0.25, 0.5, 1.0, 2.0))
        self.assertTrue(torch.isfinite(none))
        self.assertTrue(torch.isfinite(tuple_alpha))
        self.assertFalse(torch.allclose(none, tuple_alpha))

    def test_combined_component_weighting(self):
        logits = torch.randn(1, 4, 4, 4)
        target = torch.tensor([[[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 255, 3]]])
        valid = torch.ones(1, 4, 4, dtype=torch.bool)
        cfg = SegmentationLossConfig(
            num_classes=4,
            loss_type="combined",
            ce_weight=0.25,
            dice_weight=0.75,
            focal_gamma=2.0,
        )
        result = combined_segmentation_loss(logits, target, valid, config=cfg)
        expected = (
            0.5 * cfg.ce_weight * result.components["ce"]
            + 0.5 * cfg.dice_weight * result.components["dice"]
            + result.components["focal"]
        )
        self.assertTrue(torch.allclose(result.total, expected, atol=1e-6))
        self.assertEqual(set(result.components), {"ce", "dice", "focal"})

    def test_cuda_forward_backward_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        logits, target, valid = self.make_batch(2, device="cuda")
        losses = (
            build_loss({"loss_type": "ce_dice"})(logits, target, valid).total,
            build_loss({"loss_type": "focal_dice"})(logits, target, valid).total,
            build_loss({"loss_type": "tversky_ce"})(logits, target, valid).total,
            build_loss({"loss_type": "combined"})(logits, target, valid).total,
        )
        for loss in losses:
            logits.grad = None
            self.assertTrue(torch.isfinite(loss))
            loss.backward(retain_graph=True)
            self.assertIsNotNone(logits.grad)
            self.assertTrue(torch.isfinite(logits.grad).all())
