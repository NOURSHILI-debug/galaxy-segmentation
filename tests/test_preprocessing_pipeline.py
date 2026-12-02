"""Tests for the E0-E4 preprocessing pipeline and the real-data smoke test."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

import torch

from src.preprocessing._common import PreprocessingError, apply_invalid_fill, resolve_valid_mask
from src.preprocessing.background import BackgroundConfig, subtract_background_image
from src.preprocessing.enhancement import FluxAsinhStretch, clahe_available
from src.preprocessing.normalization import NormalizationConfig, normalize_image
from src.preprocessing.pipeline import (
    OPERATION_ORDER,
    AsinhConfig,
    PreprocessingConfig,
    preprocess_image,
    preprocess_sample,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _e4_config() -> PreprocessingConfig:
    return PreprocessingConfig(
        normalize=NormalizationConfig(0.5, 99.5),
        background=BackgroundConfig(method="grid_median", grid_size=2),
        asinh=AsinhConfig(softening=1.0),
    )


class TestOperationSelection(unittest.TestCase):
    def test_default_config_is_e0_baseline(self):
        config = PreprocessingConfig()
        self.assertEqual(config.applied_operations(), ("normalize",))
        result = preprocess_image(torch.rand(5, 8, 8), None, config)
        self.assertEqual(result["applied_operations"], ["normalize"])

    def test_operation_order_is_fixed(self):
        self.assertEqual(OPERATION_ORDER, ("background", "asinh", "normalize", "contrast"))
        config = _e4_config()
        self.assertEqual(config.applied_operations(), ("background", "asinh", "normalize"))

    def test_individual_operations_can_be_disabled(self):
        image = torch.linspace(-2.0, 4.0, 5 * 8 * 8).reshape(5, 8, 8)
        valid = torch.ones(8, 8, dtype=torch.bool)
        background_only = preprocess_image(
            image, valid, PreprocessingConfig(normalize=None, background=BackgroundConfig())
        )
        self.assertEqual(background_only["applied_operations"], ["background"])
        self.assertTrue(torch.isfinite(background_only["image"]).all())

    def test_e4_matches_manual_operation_sequence(self):
        torch.manual_seed(0)
        image = torch.randn(5, 16, 16) * 10.0
        valid = torch.ones(16, 16, dtype=torch.bool)
        config = _e4_config()

        result = preprocess_image(image, valid, config)

        manual, _ = subtract_background_image(image.clone(), valid, config.background)
        for index in range(5):
            manual[index] = FluxAsinhStretch(
                config.asinh.for_band(index, 5)
            )(manual[index])
        manual, _ = normalize_image(manual, valid, config.normalize)
        manual = apply_invalid_fill(manual, resolve_valid_mask(image, valid), 0.0)

        self.assertTrue(torch.allclose(result["image"], manual, atol=1e-5, rtol=1e-5))


class TestOutputContract(unittest.TestCase):
    def test_output_is_finite_float32_with_preserved_validity(self):
        image = torch.randn(5, 10, 7)
        image[0, 0, 0] = float("nan")
        image[2, 3, 4] = float("inf")
        supplied = torch.ones(10, 7, dtype=torch.bool)
        supplied[1, 1] = False
        supplied_before = supplied.clone()
        image_before = image.clone()

        result = preprocess_image(image, supplied, _e4_config())

        self.assertEqual(tuple(result["image"].shape), (5, 10, 7))
        self.assertEqual(result["image"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(result["image"]).all())
        self.assertEqual(result["valid_mask"].dtype, torch.bool)
        self.assertFalse(bool(result["valid_mask"][1, 1]))
        self.assertFalse(bool(result["valid_mask"][0, 0]))
        self.assertFalse(bool(result["valid_mask"][3, 4]))
        self.assertTrue(torch.equal(supplied, supplied_before))
        self.assertTrue(torch.equal(torch.isnan(image), torch.isnan(image_before)))
        self.assertTrue(
            torch.equal(image[torch.isfinite(image)], image_before[torch.isfinite(image_before)])
        )

    def test_invalid_pixels_receive_the_configured_fill(self):
        image = torch.ones(2, 4, 4) * 3.0
        image[0, 0, 0] = float("nan")
        valid = torch.ones(4, 4, dtype=torch.bool)
        valid[3, 3] = False
        config = PreprocessingConfig(invalid_fill=-7.0)
        result = preprocess_image(image, valid, config)
        self.assertEqual(float(result["image"][0, 0, 0]), -7.0)
        self.assertTrue(torch.all(result["image"][:, 3, 3] == -7.0))
        self.assertTrue(torch.isfinite(result["image"]).all())

    def test_all_invalid_image_is_finite(self):
        image = torch.full((5, 6, 6), float("nan"))
        result = preprocess_image(image, None, PreprocessingConfig())
        self.assertTrue(torch.isfinite(result["image"]).all())
        self.assertTrue(torch.equal(result["image"], torch.zeros(5, 6, 6)))
        self.assertFalse(bool(result["valid_mask"].any()))

    def test_constant_bands_remain_finite_at_e4(self):
        image = torch.full((5, 8, 8), 12.5)
        result = preprocess_image(image, None, _e4_config())
        self.assertTrue(torch.isfinite(result["image"]).all())

    def test_per_band_independence(self):
        base = torch.linspace(-1.0, 2.0, 64).reshape(1, 8, 8)
        image = torch.cat([base, base * 1000.0], dim=0)
        result = preprocess_image(image, None, PreprocessingConfig())
        self.assertTrue(torch.allclose(result["image"][0], result["image"][1], atol=1e-5))

    def test_deterministic_repeated_execution(self):
        torch.manual_seed(7)
        image = torch.randn(5, 12, 12) * 5.0
        image[1, 2, 3] = float("nan")
        config = _e4_config()
        first = preprocess_image(image, None, config)
        second = preprocess_image(image, None, config)
        self.assertTrue(torch.equal(first["image"], second["image"]))
        self.assertEqual(first["config_digest"], second["config_digest"])
        self.assertEqual(json.dumps(first["config"], sort_keys=True), json.dumps(second["config"], sort_keys=True))


class TestConfigReproducibility(unittest.TestCase):
    def test_dict_and_json_round_trip(self):
        config = _e4_config()
        self.assertEqual(PreprocessingConfig.from_dict(config.to_dict()), config)
        self.assertEqual(PreprocessingConfig.from_json(config.to_json()), config)

    def test_digest_is_stable_and_sensitive(self):
        config = _e4_config()
        self.assertEqual(config.digest(), PreprocessingConfig.from_json(config.to_json()).digest())
        changed = PreprocessingConfig(
            normalize=NormalizationConfig(1.0, 99.0),
            background=config.background,
            asinh=config.asinh,
        )
        self.assertNotEqual(config.digest(), changed.digest())

    def test_serialised_operation_order_is_explicit(self):
        payload = _e4_config().to_dict()
        self.assertEqual(payload["operation_order"], list(OPERATION_ORDER))
        self.assertIsNone(payload["contrast"])
        payload["operation_order"] = ["normalize", "background", "asinh", "contrast"]
        with self.assertRaises(PreprocessingError):
            PreprocessingConfig.from_dict(payload)

    def test_invalid_fill_must_be_finite(self):
        with self.assertRaises(PreprocessingError):
            PreprocessingConfig(invalid_fill=float("nan"))
        with self.assertRaises(PreprocessingError):
            PreprocessingConfig(invalid_fill=float("inf"))

    def test_contrast_requires_normalisation(self):
        if not clahe_available():
            self.skipTest("ContrastConfig cannot be constructed without OpenCV.")
        from src.preprocessing.pipeline import ContrastConfig

        with self.assertRaises(PreprocessingError):
            PreprocessingConfig(normalize=None, contrast=ContrastConfig())

    def test_reference_yaml_profile_is_loadable(self):
        import yaml

        path = REPO_ROOT / "configs/preprocessing.yaml"
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = PreprocessingConfig.from_dict(payload)
        self.assertEqual(config.applied_operations(), ("normalize",))
        self.assertEqual(config, PreprocessingConfig())


class TestSampleIdentity(unittest.TestCase):
    def test_band_identity_and_order_are_preserved(self):
        loaded = {
            "image": torch.rand(5, 8, 8),
            "valid_mask": torch.ones(8, 8, dtype=torch.bool),
            "sample_id": "sample-42",
            "band_indices": [4, 2, 0],
            "band_names": ["y", "i", "g"],
        }
        # Simulate a three-channel selection without touching model code.
        loaded["image"] = loaded["image"][:3]
        result = preprocess_sample(loaded, None, PreprocessingConfig())
        self.assertEqual(result["sample_id"], "sample-42")
        self.assertEqual(result["band_indices"], [4, 2, 0])
        self.assertEqual(result["band_names"], ["y", "i", "g"])
        self.assertEqual(result["channel_count"], 3)

    def test_mask_is_passed_through_unchanged(self):
        image_result = {
            "image": torch.rand(5, 8, 8),
            "valid_mask": torch.ones(8, 8, dtype=torch.bool),
            "sample_id": "s-1",
            "band_indices": [0, 1, 2, 3, 4],
            "band_names": ["g", "r", "i", "z", "y"],
        }
        mask = torch.randint(0, 4, (8, 8), dtype=torch.int64)
        mask[0, 0] = 255
        before = mask.clone()
        result = preprocess_sample(image_result, {"mask": mask}, _e4_config())
        self.assertIs(result["mask"], mask)
        self.assertTrue(torch.equal(result["mask"], before))
        self.assertEqual(result["mask"].dtype, torch.int64)
        self.assertEqual(int(result["mask"][0, 0]), 255)

    def test_missing_mask_key_is_rejected(self):
        image_result = {"image": torch.rand(5, 4, 4), "valid_mask": torch.ones(4, 4, dtype=torch.bool)}
        with self.assertRaises(TypeError):
            preprocess_sample(image_result, {"not_mask": torch.zeros(4, 4, dtype=torch.int64)})


class TestRealDataSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = REPO_ROOT / "dataset/metadata/manifest.csv"
        cls.raw = REPO_ROOT / "dataset/raw"
        if not cls.manifest.is_file() or not cls.raw.is_dir():
            raise unittest.SkipTest("Real dataset artifacts are not available.")

    def _load(self, sample_id: str):
        from src.data.fits_loader import load_image_fits, load_mask_fits

        with self.manifest.open("r", encoding="utf-8", newline="") as handle:
            rows = {row["sample_id"]: row for row in csv.DictReader(handle)}
        row = rows[sample_id]
        return (
            load_image_fits(REPO_ROOT / row["image_path"]),
            load_mask_fits(REPO_ROOT / row["mask_path"]),
        )

    def test_fully_valid_sample_end_to_end(self):
        image_result, mask_result = self._load("1-100523")
        self.assertTrue(bool(image_result["valid_mask"].all()))
        for config in (PreprocessingConfig(), _e4_config()):
            result = preprocess_sample(image_result, mask_result, config)
            self.assertEqual(tuple(result["image"].shape), (5, 208, 208))
            self.assertEqual(result["image"].dtype, torch.float32)
            self.assertTrue(torch.isfinite(result["image"]).all())
            self.assertEqual(result["sample_id"], "1-100523")
            self.assertEqual(result["band_indices"], [0, 1, 2, 3, 4])
            self.assertEqual(result["band_names"], ["g", "r", "i", "z", "y"])
            self.assertTrue(torch.equal(result["mask"], mask_result["mask"]))

    def test_known_nan_sample_is_handled_without_hardcoding_counts(self):
        image_result, _ = self._load("1-103458")
        non_finite_bands = [index for index, count in image_result["non_finite_counts"].items() if count > 0]
        self.assertTrue(non_finite_bands, "Expected at least one non-finite band in the smoke sample.")
        self.assertFalse(bool(image_result["valid_mask"].all()))

        result = preprocess_sample(image_result, None, _e4_config())
        self.assertTrue(torch.isfinite(result["image"]).all())
        self.assertFalse(bool(result["valid_mask"].all()))
        invalid = ~result["valid_mask"]
        self.assertTrue(torch.all(result["image"][:, invalid] == 0.0))


if __name__ == "__main__":
    unittest.main()
