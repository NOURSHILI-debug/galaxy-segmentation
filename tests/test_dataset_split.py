"""Focused tests for D4 deterministic sample-level dataset splitting."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.data.dataset_index import DatasetIndexError, read_manifest, write_manifest
from src.data.split_dataset import (
    DEFAULT_SPLIT_SEED,
    SPLIT_NAMES,
    SplitError,
    assign_split_ids,
    build_split_summary,
    exact_split_counts,
    generate_splits,
    load_class_presence,
    validate_split_ratios,
    validate_split_seed,
)


class _TempManifest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp(prefix="d4_test_")
        self.root = Path(self._tmp)
        self.raw = self.root / "raw"
        self.raw.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def make_rows(self, count: int, prefix: str = "s") -> list[dict]:
        rows: list[dict] = []
        for index in range(count):
            sample_id = f"{prefix}-{index:04d}"
            image_path = f"raw/imagedata_{sample_id}.fits"
            mask_path = f"raw/mask_{sample_id}.fits"
            (self.root / image_path).write_bytes(b"")
            (self.root / mask_path).write_bytes(b"")
            rows.append(
                {
                    "sample_id": sample_id,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "height": 8,
                    "width": 8,
                }
            )
        return rows

    def write_manifest(self, rows: list[dict], name: str = "manifest.csv") -> Path:
        path = self.root / name
        write_manifest(rows, path)
        return path

    def write_audit(
        self,
        rows: list[dict],
        presence: dict[str, set[int]],
        name: str = "mask_audit.json",
    ) -> Path:
        files = []
        for row in rows:
            sample_id = row["sample_id"]
            values = sorted(presence[sample_id])
            frequencies = [{"value": 0.0, "pixel_count": 64 - 4 * len(values)}]
            frequencies.extend(
                {"value": float(value), "pixel_count": 4} for value in values
            )
            files.append(
                {
                    "sample_id": sample_id,
                    "path": row["mask_path"],
                    "hdus": [
                        {
                            "index": 0,
                            "has_data": True,
                            "shape": [8, 8],
                            "non_finite_count": 0,
                            "integer_like": True,
                            "raw_value_frequencies": frequencies,
                        }
                    ],
                }
            )
        path = self.root / name
        path.write_text(
            json.dumps({"mask_statistics": {"files": files}}),
            encoding="utf-8",
        )
        return path


class TestExactSplitCounts(unittest.TestCase):
    def test_standard_70_15_15(self):
        self.assertEqual(
            exact_split_counts(100), {"train": 70, "val": 15, "test": 15}
        )

    def test_counts_sum_exactly_for_many_sizes(self):
        ratios = (0.7, 0.15, 0.15)
        for count in range(0, 500):
            result = exact_split_counts(count, ratios)
            self.assertEqual(sum(result.values()), count)
            self.assertEqual(set(result), set(SPLIT_NAMES))
            for name, ratio in zip(SPLIT_NAMES, ratios):
                self.assertLessEqual(abs(result[name] - count * ratio), 1.0)

    def test_documented_tie_break_order(self):
        # 10 -> floors 7,1,1; one remainder; val and test tie at .5 -> val wins.
        self.assertEqual(exact_split_counts(10), {"train": 7, "val": 2, "test": 1})

    def test_small_manifest_rounding(self):
        self.assertEqual(exact_split_counts(7), {"train": 5, "val": 1, "test": 1})

    def test_invalid_ratios_are_rejected(self):
        invalid = [
            (0.7, 0.2),
            (0.7, 0.15, 0.2),
            (-0.1, 0.8, 0.3),
            (1.2, -0.1, -0.1),
            (0.0, 0.5, 0.5),
            (float("nan"), 0.5, 0.5),
            (float("inf"), 0.0, 0.0),
            ("0.7", 0.15, 0.15),
            True,
        ]
        for ratios in invalid:
            with self.assertRaises(SplitError):
                validate_split_ratios(ratios)

    def test_invalid_sample_count_is_rejected(self):
        for value in (-1, 1.5, True, "10"):
            with self.assertRaises(SplitError):
                exact_split_counts(value)


class TestAssignment(unittest.TestCase):
    def test_class_aware_assignment_is_exact_and_cover_all_samples(self):
        ids = [f"s-{index:03d}" for index in range(40)]
        presence = {
            sample_id: ({1, 2, 3, 4} if index < 20 else ({1} if index < 30 else {4}))
            for index, sample_id in enumerate(ids)
        }
        assignments = assign_split_ids(
            ids, {"train": 28, "val": 6, "test": 6}, class_presence=presence
        )
        self.assertEqual({name: len(values) for name, values in assignments.items()}, {"train": 28, "val": 6, "test": 6})
        union = [sample_id for values in assignments.values() for sample_id in values]
        self.assertEqual(len(union), len(set(union)))
        self.assertEqual(set(union), set(ids))
        for name in SPLIT_NAMES:
            present = {value for sample_id in assignments[name] for value in presence[sample_id]}
            self.assertIn(1, present)
            self.assertIn(4, present)

    def test_assignment_is_independent_of_input_order(self):
        ids = [f"s-{index:03d}" for index in range(30)]
        counts = {"train": 21, "val": 5, "test": 4}
        first = assign_split_ids(ids, counts, seed=42)
        second = assign_split_ids(list(reversed(ids)), counts, seed=42)
        self.assertEqual(first, second)

    def test_same_seed_is_identical_and_different_seed_differs(self):
        ids = [f"s-{index:03d}" for index in range(60)]
        counts = {"train": 42, "val": 9, "test": 9}
        first = assign_split_ids(ids, counts, seed=42)
        second = assign_split_ids(ids, counts, seed=42)
        other = assign_split_ids(ids, counts, seed=43)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(SplitError):
            assign_split_ids(["a", "a", "b"], {"train": 2, "val": 1, "test": 0})

    def test_counts_must_match_sample_count(self):
        with self.assertRaises(SplitError):
            assign_split_ids(["a", "b"], {"train": 1, "val": 1, "test": 1})

    def test_presence_must_cover_exactly_manifest_ids(self):
        counts = {"train": 2, "val": 1, "test": 1}
        with self.assertRaises(SplitError):
            assign_split_ids(
                ["a", "b", "c", "d"], counts, class_presence={"a": {1}, "b": {2}, "c": {3}}
            )
        with self.assertRaises(SplitError):
            assign_split_ids(
                ["a", "b", "c", "d"],
                counts,
                class_presence={"a": {1}, "b": {2}, "c": {3}, "d": {4}, "extra": {1}},
            )

    def test_invalid_presence_values_are_rejected(self):
        with self.assertRaises(SplitError):
            assign_split_ids(
                ["a"], {"train": 1, "val": 0, "test": 0}, class_presence={"a": {0}}
            )
        with self.assertRaises(SplitError):
            assign_split_ids(
                ["a"], {"train": 1, "val": 0, "test": 0}, class_presence={"a": {5}}
            )

    def test_invalid_seed_is_rejected(self):
        for value in (-1, 1.5, True, "42"):
            with self.assertRaises(SplitError):
                validate_split_seed(value)


class TestGeneratedArtifacts(_TempManifest):
    def test_rows_columns_sorting_and_pairing_are_preserved(self):
        rows = self.make_rows(30)
        manifest = self.write_manifest(rows)
        result = generate_splits(manifest, self.root / "out", repo_root=self.root)
        manifest_by_id = {row["sample_id"]: row for row in rows}

        seen_paths: set[str] = set()
        for name in SPLIT_NAMES:
            split = read_manifest(self.root / "out" / f"{name}.csv")
            self.assertEqual([row["sample_id"] for row in split], sorted(row["sample_id"] for row in split))
            for row in split:
                self.assertEqual(list(row), ["sample_id", "image_path", "mask_path", "height", "width"])
                self.assertEqual(row, manifest_by_id[row["sample_id"]])
                self.assertNotIn(row["image_path"], seen_paths)
                self.assertNotIn(row["mask_path"], seen_paths)
                seen_paths.update((row["image_path"], row["mask_path"]))
            self.assertEqual(len(split), len(result["splits"][name]))

    def test_summary_structure_and_validation(self):
        rows = self.make_rows(40)
        manifest = self.write_manifest(rows)
        result = generate_splits(
            manifest,
            self.root / "out",
            repo_root=self.root,
            seed=DEFAULT_SPLIT_SEED,
        )
        summary = json.loads((self.root / "out" / "split_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(summary["schema_version"], "d4.1")
        self.assertEqual(summary["input"]["manifest_path"], "manifest.csv")
        self.assertEqual(summary["input"]["manifest_row_count"], 40)
        self.assertEqual(summary["configuration"]["seed"], 42)
        self.assertEqual(summary["configuration"]["ratios"], {"train": 0.7, "val": 0.15, "test": 0.15})
        self.assertEqual(summary["configuration"]["method"], "seeded_random_sha256")
        self.assertFalse(summary["configuration"]["class_aware"])
        self.assertEqual(summary["splits"]["train"]["row_count"], 28)
        self.assertEqual(summary["splits"]["train"]["percentage"], 70.0)
        self.assertEqual(summary["validation"]["status"], "ok")
        self.assertEqual(summary["validation"]["blocking_failures"], [])
        self.assertTrue(summary["size_check"]["counts_sum_to_manifest"])
        self.assertFalse(summary["class_diagnostics"]["available"])
        self.assertEqual(result["summary"], summary)

        keys: set[str] = set()

        def walk(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    keys.add(key.lower())
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)

        walk(summary)
        self.assertFalse(keys & {"timestamp", "generated_at", "created_at", "date"})

    def test_repeated_generation_is_byte_identical(self):
        rows = self.make_rows(25)
        manifest = self.write_manifest(rows)
        first = self.root / "out_a"
        second = self.root / "out_b"
        generate_splits(manifest, first, repo_root=self.root)
        generate_splits(manifest, second, repo_root=self.root)

        for name in ("train.csv", "val.csv", "test.csv", "split_summary.json"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
        for name in SPLIT_NAMES:
            self.assertNotIn(b"\r", (first / f"{name}.csv").read_bytes())

    def test_missing_manifest_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            generate_splits(self.root / "absent.csv", self.root / "out", repo_root=self.root)

    def test_empty_manifest_is_rejected(self):
        manifest = self.write_manifest([])
        with self.assertRaises(SplitError):
            generate_splits(manifest, self.root / "out", repo_root=self.root)

    def test_duplicate_sample_ids_in_manifest_are_rejected(self):
        rows = self.make_rows(4)
        manifest = self.write_manifest(rows + [rows[0]])
        with self.assertRaises(SplitError):
            generate_splits(manifest, self.root / "out", repo_root=self.root)

    def test_invalid_columns_are_rejected(self):
        path = self.root / "bad.csv"
        path.write_text("sample_id,image_path,mask_path,height\ns-0000,a,b,8\n", encoding="utf-8")
        with self.assertRaises(DatasetIndexError):
            generate_splits(path, self.root / "out", repo_root=self.root)

    def test_missing_referenced_file_is_rejected(self):
        rows = self.make_rows(10)
        manifest = self.write_manifest(rows)
        (self.root / rows[3]["mask_path"]).unlink()
        with self.assertRaises(SplitError):
            generate_splits(manifest, self.root / "out", repo_root=self.root)
        self.assertFalse((self.root / "out" / "train.csv").exists())

    def test_invalid_ratios_and_seed_in_generation(self):
        rows = self.make_rows(6)
        manifest = self.write_manifest(rows)
        with self.assertRaises(SplitError):
            generate_splits(manifest, self.root / "out", repo_root=self.root, ratios=(0.5, 0.5, 0.5))
        with self.assertRaises(SplitError):
            generate_splits(manifest, self.root / "out", repo_root=self.root, seed=-1)

    def test_both_audit_and_presence_are_rejected(self):
        rows = self.make_rows(4)
        manifest = self.write_manifest(rows)
        with self.assertRaises(SplitError):
            generate_splits(
                manifest,
                self.root / "out",
                repo_root=self.root,
                audit_path=self.root / "audit.json",
                class_presence={row["sample_id"]: {1} for row in rows},
            )


class TestAuditPresence(_TempManifest):
    def _fixture(self, count: int = 24):
        rows = self.make_rows(count)
        presence = {
            row["sample_id"]: (
                {1, 2, 3, 4}
                if index % 3 == 0
                else ({1} if index % 2 == 0 else {1, 4})
            )
            for index, row in enumerate(rows)
        }
        audit = self.write_audit(rows, presence)
        manifest = self.write_manifest(rows)
        return rows, presence, audit, manifest

    def test_parses_presence_and_pixel_counts(self):
        rows, presence, audit, _ = self._fixture(6)
        loaded, pixels, status = load_class_presence(audit, rows, repo_root=self.root)
        self.assertEqual(loaded, {sample_id: frozenset(values) for sample_id, values in presence.items()})
        for sample_id, values in presence.items():
            for value in values:
                self.assertEqual(pixels[sample_id][value], 4)
        self.assertTrue(status["validated_against_manifest"])
        self.assertEqual(status["manifest_sample_count"], 6)

    def test_generation_uses_class_aware_method(self):
        rows, presence, audit, manifest = self._fixture(30)
        result = generate_splits(
            manifest, self.root / "out", repo_root=self.root, audit_path=audit
        )
        summary = result["summary"]
        self.assertEqual(
            summary["configuration"]["method"], "class_presence_signature_stratification"
        )
        self.assertTrue(summary["configuration"]["class_aware"])
        self.assertEqual(summary["validation"]["status"], "ok")
        self.assertTrue(summary["class_diagnostics"]["available"])
        self.assertEqual(
            summary["class_diagnostics"]["source_status"]["source"], "mask_audit.json"
        )
        for value in ("1", "2", "3", "4"):
            total = summary["class_diagnostics"]["totals"]["raw_values"][value][
                "sample_presence_count"
            ]
            split_total = sum(
                summary["class_diagnostics"]["splits"][name]["classes"][value][
                    "sample_presence_count"
                ]
                for name in SPLIT_NAMES
            )
            self.assertEqual(total, split_total)
        self.assertGreater(
            summary["class_diagnostics"]["totals"]["raw_values"]["1"]["pixel_count"], 0
        )
        self.assertIn("not individual pixel counts", summary["class_diagnostics"]["limitation"])

    def test_repeated_class_aware_generation_is_byte_identical(self):
        rows, presence, audit, manifest = self._fixture(18)
        first = self.root / "out_a"
        second = self.root / "out_b"
        generate_splits(manifest, first, repo_root=self.root, audit_path=audit)
        generate_splits(manifest, second, repo_root=self.root, audit_path=audit)
        for name in ("train.csv", "val.csv", "test.csv", "split_summary.json"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

    def test_missing_audit_record_is_rejected(self):
        rows, presence, audit, _ = self._fixture(4)
        data = json.loads(audit.read_text(encoding="utf-8"))
        data["mask_statistics"]["files"].pop()
        audit.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(SplitError):
            load_class_presence(audit, rows, repo_root=self.root)

    def test_audit_path_mismatch_is_rejected(self):
        rows, presence, audit, _ = self._fixture(4)
        data = json.loads(audit.read_text(encoding="utf-8"))
        data["mask_statistics"]["files"][0]["path"] = "raw/mask_wrong.fits"
        audit.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(SplitError):
            load_class_presence(audit, rows, repo_root=self.root)

    def test_invalid_audit_values_are_rejected(self):
        rows, presence, audit, _ = self._fixture(4)
        for mutate in (
            "out_of_range",
            "non_integer",
            "non_integer_like",
            "no_frequencies",
            "frequency_sum_mismatch",
        ):
            data = json.loads(audit.read_text(encoding="utf-8"))
            record = data["mask_statistics"]["files"][0]
            if mutate == "out_of_range":
                record["hdus"][0]["raw_value_frequencies"].append(
                    {"value": 9.0, "pixel_count": 1}
                )
            elif mutate == "non_integer":
                record["hdus"][0]["raw_value_frequencies"][1]["value"] = 1.5
            elif mutate == "non_integer_like":
                record["hdus"][0]["integer_like"] = False
            elif mutate == "frequency_sum_mismatch":
                record["hdus"][0]["raw_value_frequencies"][0]["pixel_count"] -= 1
            else:
                record["hdus"][0]["raw_value_frequencies"] = []
            path = self.root / f"bad_{mutate}.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(SplitError, msg=mutate):
                load_class_presence(path, rows, repo_root=self.root)

    def test_missing_or_unparseable_audit_is_rejected(self):
        rows, presence, audit, _ = self._fixture(3)
        with self.assertRaises(FileNotFoundError):
            load_class_presence(self.root / "absent.json", rows, repo_root=self.root)
        bad = self.root / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        with self.assertRaises(SplitError):
            load_class_presence(bad, rows, repo_root=self.root)


class TestIntegrityDetection(_TempManifest):
    def _summary(self, rows, split_rows):
        return build_split_summary(
            rows,
            split_rows,
            manifest_path=self.root / "manifest.csv",
            repo_root=self.root,
        )

    def test_overlap_and_missing_coverage_are_detected(self):
        rows = self.make_rows(10)
        self.write_manifest(rows)
        split_rows = {
            "train": rows[:4] + [rows[4], rows[4]],
            "val": [rows[4]] + rows[5:7],
            "test": rows[7:],
        }
        summary = self._summary(rows, split_rows)
        self.assertEqual(summary["validation"]["status"], "failed")
        failures = set(summary["validation"]["blocking_failures"])
        self.assertIn("split_ids_unique", failures)
        self.assertIn("no_split_overlap", failures)

    def test_missing_and_unknown_ids_are_detected(self):
        rows = self.make_rows(6)
        self.write_manifest(rows)
        split_rows = {
            "train": rows[:3],
            "val": rows[3:5],
            "test": rows[5:] + [dict(rows[0], sample_id="ghost")],
        }
        summary = self._summary(rows, split_rows)
        self.assertIn("complete_manifest_coverage", summary["validation"]["blocking_failures"])
        self.assertIn("rows_preserved", summary["validation"]["blocking_failures"])

    def test_unsorted_split_is_detected(self):
        rows = self.make_rows(6)
        self.write_manifest(rows)
        split_rows = {"train": list(reversed(rows[:3])), "val": rows[3:5], "test": rows[5:]}
        summary = self._summary(rows, split_rows)
        self.assertIn("deterministic_ordering", summary["validation"]["blocking_failures"])


class TestRealManifestIntegration(unittest.TestCase):
    """Integration/smoke test against the actual D2 manifest and mask audit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = Path(__file__).resolve().parents[1]
        cls.manifest = cls.repo / "dataset/metadata/manifest.csv"
        cls.audit = cls.repo / "dataset/metadata/mask_audit.json"
        if not cls.manifest.is_file() or not cls.audit.is_file():
            raise unittest.SkipTest("Real manifest or mask audit is not available.")
        cls.rows = read_manifest(cls.manifest)
        cls._tmp = tempfile.mkdtemp(prefix="d4_real_")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_real_split_sizes_coverage_and_class_diagnostics(self):
        self.assertEqual(len(self.rows), 2879)
        expected = exact_split_counts(len(self.rows))
        first = Path(self._tmp) / "first"
        result = generate_splits(
            self.manifest,
            first,
            repo_root=self.repo,
            audit_path=self.audit,
            seed=42,
        )
        summary = result["summary"]
        self.assertEqual(summary["validation"]["status"], "ok")
        self.assertEqual(summary["size_check"]["actual_counts"], expected)
        self.assertEqual(summary["size_check"]["actual_counts"], {"train": 2015, "val": 432, "test": 432})
        self.assertEqual(sum(summary["size_check"]["actual_counts"].values()), 2879)
        for name in SPLIT_NAMES:
            actual_percentage = 100.0 * expected[name] / len(self.rows)
            self.assertAlmostEqual(
                summary["splits"][name]["percentage"], actual_percentage, places=5
            )
        self.assertAlmostEqual(summary["splits"]["train"]["percentage"], 70.0, delta=0.05)
        self.assertAlmostEqual(summary["splits"]["val"]["percentage"], 15.0, delta=0.05)
        self.assertAlmostEqual(summary["splits"]["test"]["percentage"], 15.0, delta=0.05)

        ids: list[str] = []
        for name in SPLIT_NAMES:
            split = read_manifest(first / f"{name}.csv")
            ids.extend(row["sample_id"] for row in split)
            self.assertEqual(len(split), expected[name])
            for row in split:
                self.assertTrue((self.repo / row["image_path"]).is_file())
                self.assertTrue((self.repo / row["mask_path"]).is_file())
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {row["sample_id"] for row in self.rows})

        diagnostics = summary["class_diagnostics"]
        self.assertTrue(diagnostics["available"])
        self.assertEqual(
            diagnostics["source_status"]["source"], "dataset/metadata/mask_audit.json"
        )
        for value in ("1", "2", "3", "4"):
            total = diagnostics["totals"]["raw_values"][value]["sample_presence_count"]
            split_total = sum(
                diagnostics["splits"][name]["classes"][value]["sample_presence_count"]
                for name in SPLIT_NAMES
            )
            self.assertEqual(total, split_total)
            self.assertGreater(total, 0)
            self.assertGreater(diagnostics["totals"]["raw_values"][value]["pixel_count"], 0)

    def test_two_independent_real_generations_are_byte_identical(self):
        first = Path(self._tmp) / "independent_a"
        second = Path(self._tmp) / "independent_b"
        generate_splits(self.manifest, first, repo_root=self.repo, audit_path=self.audit)
        generate_splits(self.manifest, second, repo_root=self.repo, audit_path=self.audit)
        for name in ("train.csv", "val.csv", "test.csv", "split_summary.json"):
            self.assertEqual(
                (first / name).read_bytes(),
                (second / name).read_bytes(),
                msg=name,
            )

