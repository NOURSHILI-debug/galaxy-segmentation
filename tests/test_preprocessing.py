"""Focused tests for D3 preprocessing operations E0-E3 and configuration."""

from __future__ import annotations

import unittest

import torch

from src.preprocessing._common import PreprocessingError, apply_invalid_fill, resolve_valid_mask
from src.preprocessing.background import (
    BackgroundConfig,
    estimate_background_band,
    subtract_background_image,
)
from src.preprocessing.enhancement import (
    ClaheContrast,
    FluxAsinhStretch,
    clahe_available,
)
from src.preprocessing.normalization import (
    NormalizationConfig,
    normalize_band,
    normalize_image,
)
from src.preprocessing.pipeline import AsinhConfig, ContrastConfig


class TestNormalizationE0(unittest.TestCase):
    def test_negative_and_positive_flux_become_bounded_and_finite(self):
        band = torch.tensor(
            [[-5.0, -1.0, 0.0], [1.0, 5.0, 50.0], [500.0, 5000.0, 50000.0]]
        )
        valid = torch.ones_like(band, dtype=torch.bool)
        out, stats = normalize_band(band, valid, NormalizationConfig(0.0, 100.0))
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        self.assertEqual(stats["pixel_count"], 9)
        self.assertEqual(stats["degenerate"], 0.0)
        self.assertEqual(float(out[0, 0]), 0.0)
        self.assertEqual(float(out[-1, -1]), 1.0)

    def test_constant_band_maps_to_zeros(self):
        band = torch.full((4, 4), 7.5)
        out, stats = normalize_band(band, torch.ones(4, 4, dtype=torch.bool), NormalizationConfig())
        self.assertTrue(torch.equal(out, torch.zeros_like(band)))
        self.assertEqual(stats["degenerate"], 1.0)

    def test_band_statistics_are_independent(self):
        band_a = torch.tensor([[-5.0, 0.0], [5.0, 10.0]])
        band_b = band_a * 1000.0
        valid = torch.ones(2, 2, dtype=torch.bool)
        out_a, _ = normalize_band(band_a, valid, NormalizationConfig(0.0, 100.0))
        out_b, _ = normalize_band(band_b, valid, NormalizationConfig(0.0, 100.0))
        self.assertTrue(torch.allclose(out_a, out_b))

    def test_skewed_distribution_is_clipped(self):
        values = torch.arange(1000, dtype=torch.float32)
        band = values.reshape(40, 25) / 1000.0
        band[0, 0] = 1e9
        valid = torch.ones_like(band, dtype=torch.bool)
        out, stats = normalize_band(band, valid, NormalizationConfig(1.0, 99.0))
        self.assertLess(stats["upper"], 1e8)
        self.assertLessEqual(float(out.max()), 1.0)
        self.assertTrue(torch.isfinite(out).all())

    def test_nan_and_inf_do_not_distort_statistics(self):
        base = torch.linspace(-2.0, 5.0, 64).reshape(8, 8)
        valid = torch.ones(8, 8, dtype=torch.bool)
        missing = torch.ones(8, 8, dtype=torch.bool)
        missing[0, 0] = False
        missing[1, 1] = False
        missing[2, 2] = False
        reference, reference_stats = normalize_band(
            torch.where(missing, base, torch.full_like(base, float("nan"))),
            valid,
            NormalizationConfig(),
        )
        dirty = base.clone()
        dirty[0, 0] = float("nan")
        dirty[1, 1] = float("inf")
        dirty[2, 2] = float("-inf")
        dirty, dirty_stats = normalize_band(dirty, valid, NormalizationConfig())
        self.assertAlmostEqual(reference_stats["lower"], dirty_stats["lower"])
        self.assertAlmostEqual(reference_stats["upper"], dirty_stats["upper"])
        self.assertEqual(reference_stats["pixel_count"], dirty_stats["pixel_count"])
        self.assertTrue(torch.isfinite(dirty).all())
        self.assertTrue(torch.equal(reference, dirty))

    def test_all_invalid_input_returns_zeros(self):
        band = torch.tensor([[float("nan"), float("inf")], [float("-inf"), float("nan")]])
        out, stats = normalize_band(band, torch.zeros(2, 2, dtype=torch.bool), NormalizationConfig())
        self.assertEqual(stats["pixel_count"], 0)
        self.assertTrue(torch.equal(out, torch.zeros(2, 2)))

    def test_per_band_output_shape_and_dtype(self):
        image = torch.randn(5, 12, 9, dtype=torch.float64)
        valid = torch.ones(12, 9, dtype=torch.bool)
        out, stats = normalize_image(image, valid, NormalizationConfig())
        self.assertEqual(tuple(out.shape), (5, 12, 9))
        self.assertEqual(out.dtype, torch.float64)
        self.assertEqual(len(stats), 5)
        self.assertEqual([item["band_index"] for item in stats], [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_invalid_configurations_are_rejected(self):
        for lower, upper in ((-1.0, 99.0), (0.0, 101.0), (90.0, 90.0), (99.0, 1.0)):
            with self.assertRaises(PreprocessingError):
                NormalizationConfig(lower, upper)

    def test_input_tensor_is_not_mutated(self):
        band = torch.tensor([[-1.0, 0.0], [1.0, 2.0]])
        original = band.clone()
        normalize_band(band, torch.ones(2, 2, dtype=torch.bool), NormalizationConfig())
        self.assertTrue(torch.equal(band, original))


class TestBackgroundE1(unittest.TestCase):
    def test_spatially_varying_background_is_reduced(self):
        y, x = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
        background = 100.0 + 4.0 * (x / 15.0) + 2.0 * (y / 15.0)
        band = background + 0.5
        valid = torch.ones(16, 16, dtype=torch.bool)
        model = estimate_background_band(band, valid, BackgroundConfig(grid_size=4))
        self.assertEqual(tuple(model.shape), (16, 16))
        self.assertTrue(torch.isfinite(model).all())
        self.assertGreater(float(model.max() - model.min()), 1.0)
        corrected, _ = subtract_background_image(
            band.unsqueeze(0), valid, BackgroundConfig(grid_size=4)
        )
        self.assertLess(float(corrected.abs().mean()), 1.5)

    def test_nan_pixels_are_ignored_in_estimation(self):
        band = torch.full((8, 8), 3.0)
        band[0, 0] = float("nan")
        valid = torch.ones(8, 8, dtype=torch.bool)
        model = estimate_background_band(band, valid, BackgroundConfig(grid_size=2))
        self.assertTrue(torch.isfinite(model).all())
        self.assertTrue(torch.allclose(model, torch.full((8, 8), 3.0)))

    def test_sigma_clipped_median_resists_bright_source(self):
        band = torch.full((16, 16), 2.0)
        band[0, 0] = 1e6
        valid = torch.ones(16, 16, dtype=torch.bool)
        config = BackgroundConfig(
            method="grid_sigma_clipped_median", grid_size=2, n_sigma=3.0, max_iterations=5,
            min_pixels_per_cell=2,
        )
        model = estimate_background_band(band, valid, config)
        self.assertLess(float(model.max()), 10.0)

    def test_all_invalid_band_has_zero_background(self):
        band = torch.full((5, 5), float("nan"))
        model = estimate_background_band(
            band, torch.zeros(5, 5, dtype=torch.bool), BackgroundConfig()
        )
        self.assertTrue(torch.equal(model, torch.zeros(5, 5)))

    def test_invalid_configurations_are_rejected(self):
        with self.assertRaises(PreprocessingError):
            BackgroundConfig(method="unknown")
        with self.assertRaises(PreprocessingError):
            BackgroundConfig(grid_size=0)
        with self.assertRaises(PreprocessingError):
            BackgroundConfig(n_sigma=0.0)
        with self.assertRaises(PreprocessingError):
            BackgroundConfig(max_iterations=0)
        with self.assertRaises(PreprocessingError):
            BackgroundConfig(min_pixels_per_cell=0)

    def test_input_not_mutated(self):
        band = torch.linspace(-3.0, 9.0, 64).reshape(8, 8)
        original = band.clone()
        valid = torch.ones(8, 8, dtype=torch.bool)
        subtract_background_image(band.unsqueeze(0), valid, BackgroundConfig())
        self.assertTrue(torch.equal(band, original))


class TestAsinhE2(unittest.TestCase):
    def test_negative_flux_is_supported_and_odd_symmetric(self):
        stretch = FluxAsinhStretch(softening=2.0)
        positive = torch.tensor([0.5, 2.0, 20.0])
        negative = -positive
        out_pos = stretch(positive.reshape(1, 1, 3))
        out_neg = stretch(negative.reshape(1, 1, 3))
        self.assertTrue(torch.allclose(out_neg, -out_pos, atol=1e-6))
        self.assertTrue(torch.isfinite(out_pos).all())

    def test_near_zero_response_is_close_to_linear(self):
        softening = 1.0
        stretch = FluxAsinhStretch(softening=softening)
        x = torch.tensor([-0.01, 0.0, 0.01])
        out = stretch(x.reshape(1, 1, 3))
        self.assertTrue(torch.allclose(out, x.reshape(1, 1, 3) / softening, atol=1e-4))

    def test_large_positive_flux_is_compressed(self):
        stretch = FluxAsinhStretch(softening=1.0)
        x = torch.tensor([1.0, 10.0, 1000.0]).reshape(1, 1, 3)
        out = stretch(x)
        self.assertLess(float(out[0, 0, 1] / out[0, 0, 0]), 10.0)
        self.assertLess(float(out[0, 0, 2] / out[0, 0, 1]), 100.0)

    def test_softening_must_be_positive_finite(self):
        for value in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                FluxAsinhStretch(softening=value)
        for value in (0.0, -2.0, float("inf")):
            with self.assertRaises(PreprocessingError):
                AsinhConfig(softening=value)

    def test_per_band_softening_is_explicit(self):
        config = AsinhConfig(softening=[0.5, 1.0, 2.0, 4.0, 8.0])
        self.assertEqual(config.for_band(2, 5), 2.0)
        with self.assertRaises(PreprocessingError):
            config.for_band(0, 3)
        scalar = AsinhConfig(softening=2.5)
        self.assertEqual(scalar.for_band(4, 5), 2.5)

    def test_input_not_mutated(self):
        image = torch.linspace(-3.0, 3.0, 9).reshape(1, 3, 3)
        original = image.clone()
        FluxAsinhStretch(1.0)(image)
        self.assertTrue(torch.equal(image, original))


class TestContrastE3(unittest.TestCase):
    def test_availability_is_reported_honestly(self):
        self.assertIsInstance(clahe_available(), bool)
        if clahe_available():
            self.skipTest("OpenCV is installed; unavailable-interface behaviour not applicable.")

    def test_unavailable_clahe_raises_clear_error_without_substitution(self):
        if clahe_available():
            self.skipTest("OpenCV is installed; CLAHE is available in this environment.")
        with self.assertRaises(PreprocessingError) as caught:
            ClaheContrast()
        self.assertIn("CLAHE", str(caught.exception))
        self.assertIn("opencv", str(caught.exception).lower())
        with self.assertRaises(PreprocessingError):
            ContrastConfig()


class TestValidityPolicy(unittest.TestCase):
    def test_supplied_mask_is_anded_with_finiteness(self):
        image = torch.ones(2, 3, 3)
        image[0, 0, 0] = float("nan")
        supplied = torch.ones(3, 3, dtype=torch.bool)
        resolved = resolve_valid_mask(image, supplied)
        self.assertFalse(bool(resolved[0, 0]))
        self.assertTrue(bool(resolved[1, 1]))

    def test_invalid_pixels_are_filled_deterministically(self):
        image = torch.ones(2, 4, 4)
        valid = torch.ones(4, 4, dtype=torch.bool)
        image[1, 2, 2] = float("nan")
        image[0, 3, 3] = float("inf")
        valid[0, 0] = False
        resolved = resolve_valid_mask(image, valid)
        filled = apply_invalid_fill(image, resolved, -9.0)
        self.assertTrue(torch.isfinite(filled).all())
        self.assertEqual(float(filled[1, 2, 2]), -9.0)
        self.assertEqual(float(filled[0, 3, 3]), -9.0)
        self.assertEqual(float(filled[:, 0, 0][0]), -9.0)
        self.assertEqual(float(filled[:, 1, 1][0]), 1.0)

    def test_non_finite_fill_value_is_rejected(self):
        image = torch.ones(1, 2, 2)
        valid = torch.ones(2, 2, dtype=torch.bool)
        with self.assertRaises(PreprocessingError):
            apply_invalid_fill(image, valid, float("nan"))


if __name__ == "__main__":
    unittest.main()
