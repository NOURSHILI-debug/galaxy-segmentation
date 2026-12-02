"""D4 — deterministic, sample-level train/validation/test splits.

Splitting is performed on the original galaxy sample IDs from the D2 manifest,
before any patch extraction or augmentation.  Image-mask rows are kept intact;
pixels and crops are never split independently.

Method
------
When verified per-sample class-presence information is available (from
``dataset/metadata/mask_audit.json``), this module uses **class-presence
signature stratification**:

1. Each sample receives a signature: the sorted set of raw trainable mask
   values (1=core, 2=bar, 3=arms, 4=star) that actually occur in its mask.
   Raw 0 is ignore and is never used as a class.
2. Samples are grouped by signature.  Groups are processed smallest-first so
   rare signatures are placed while all split capacities are still open.
3. Each group is allocated across splits in proportion to the *remaining*
   capacities using largest-remainder apportionment.  This guarantees exact
   global split sizes while keeping every signature's representation close to
   the requested ratios.
4. Within a group, sample order is the SHA-256 sort key
   ``sha256("<seed>:<sample_id>")``.  This is deterministic across runs,
   platforms, and Python versions and avoids reliance on RNG state.

If no verified class-presence information is supplied, a documented fallback
orders all sample IDs by the same SHA-256 key and fills the exact quotas
sequentially.  The summary records which method was used and its limitation.

Rounding
--------
For ``n`` samples and ratios ``(r_train, r_val, r_test)``:

1. ``base = floor(n * r)`` for each split;
2. the remaining samples are assigned one each in descending order of
   fractional part ``n * r - base``;
3. ties break in the fixed order train, val, test.

The counts always sum exactly to ``n``.  No split size is hardcoded.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.data.dataset_index import (
    MANIFEST_COLUMNS,
    read_manifest,
    repo_root_default,
    validate_manifest,
    write_manifest,
)

__all__ = [
    "DEFAULT_SPLIT_RATIOS",
    "DEFAULT_SPLIT_SEED",
    "SPLIT_NAMES",
    "SPLIT_SCHEMA_VERSION",
    "TRAINABLE_RAW_VALUES",
    "SplitError",
    "assign_split_ids",
    "build_split_summary",
    "exact_split_counts",
    "generate_splits",
    "load_class_presence",
    "validate_split_ratios",
    "validate_split_seed",
    "write_split_summary",
]

SPLIT_SCHEMA_VERSION = "d4.1"
SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")
DEFAULT_SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)
DEFAULT_SPLIT_SEED = 42
TRAINABLE_RAW_VALUES: tuple[int, ...] = (1, 2, 3, 4)
RAW_CLASS_NAMES: dict[int, str] = {
    1: "Galaxy center or core",
    2: "Galaxy bar",
    3: "Galaxy arms",
    4: "Star",
}
ROUNDING_POLICY = (
    "floor each requested count, then assign the remaining samples one each "
    "in descending fractional-part order; ties break train, val, test"
)


class SplitError(ValueError):
    """Raised when splitting input, configuration, or outputs are invalid."""


def validate_split_ratios(ratios: Sequence[float]) -> tuple[float, float, float]:
    """Validate three positive ratios that sum to 1."""
    if isinstance(ratios, (str, bytes)) or not hasattr(ratios, "__len__"):
        raise SplitError(f"ratios must be a sequence of three numbers; received {ratios!r}.")
    values = tuple(ratios)
    if len(values) != 3:
        raise SplitError(f"ratios must contain exactly three values; received {len(values)}.")
    numeric: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SplitError(f"ratio values must be numbers; received {value!r}.")
        number = float(value)
        if not math.isfinite(number):
            raise SplitError(f"ratio values must be finite; received {value!r}.")
        if not (0.0 < number <= 1.0):
            raise SplitError(f"ratio values must be in (0, 1]; received {number!r}.")
        numeric.append(number)
    if not math.isclose(sum(numeric), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise SplitError(
            f"ratios must sum to 1.0 within 1e-9; received sum {sum(numeric)!r}."
        )
    return tuple(numeric)  # type: ignore[return-value]


def validate_split_seed(seed: int) -> int:
    """Validate a non-negative integer random seed."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SplitError(f"seed must be an integer; received {seed!r}.")
    if seed < 0:
        raise SplitError(f"seed must be >= 0; received {seed!r}.")
    return int(seed)


def exact_split_counts(
    sample_count: int,
    ratios: Sequence[float] = DEFAULT_SPLIT_RATIOS,
) -> dict[str, int]:
    """Return exact integer split sizes using the documented rounding policy."""
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise SplitError(f"sample_count must be an integer; received {sample_count!r}.")
    if sample_count < 0:
        raise SplitError(f"sample_count must be >= 0; received {sample_count!r}.")
    validated = validate_split_ratios(ratios)

    requested = [sample_count * ratio for ratio in validated]
    counts = [int(math.floor(value)) for value in requested]
    remainder = sample_count - sum(counts)
    order = sorted(
        range(3),
        key=lambda index: (-(requested[index] - counts[index]), index),
    )
    for index in order[:remainder]:
        counts[index] += 1

    result = dict(zip(SPLIT_NAMES, counts))
    if sum(result.values()) != sample_count:  # defensive invariant
        raise SplitError("Internal rounding error: split counts do not sum to sample_count.")
    return result


def _hash_key(seed: int, sample_id: str) -> tuple[bytes, str]:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return digest, sample_id


def hashed_sample_order(sample_ids: Iterable[str], seed: int) -> list[str]:
    """Return a deterministic seed-dependent order of sample IDs."""
    return sorted(sample_ids, key=lambda sample_id: _hash_key(seed, sample_id))


def _normalise_signature(values: Iterable[int]) -> tuple[int, ...]:
    signature: set[int] = set()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise SplitError(f"class presence values must be integers; received {value!r}.")
        if value not in TRAINABLE_RAW_VALUES:
            raise SplitError(
                f"class presence values must be in {TRAINABLE_RAW_VALUES}; received {value!r}."
            )
        signature.add(value)
    return tuple(sorted(signature))


def _allocate_group(
    group_size: int,
    remaining: list[int],
    remaining_total: int,
) -> list[int]:
    """Apportion one signature group across splits without exceeding capacity."""
    if group_size > remaining_total:
        raise SplitError("Internal error: group size exceeds remaining capacity.")
    if remaining_total == 0:
        raise SplitError("Internal error: cannot allocate from zero remaining capacity.")

    ideal = [group_size * capacity / remaining_total for capacity in remaining]
    allocation = [
        min(remaining[index], int(math.floor(ideal[index]))) for index in range(3)
    ]
    left = group_size - sum(allocation)
    while left > 0:
        candidates = [
            index for index in range(3) if allocation[index] < remaining[index]
        ]
        if not candidates:
            raise SplitError("Internal error: no split capacity remains during allocation.")
        best = max(candidates, key=lambda index: (ideal[index] - allocation[index], -index))
        allocation[best] += 1
        left -= 1
    return allocation


def assign_split_ids(
    sample_ids: Sequence[str],
    counts: Mapping[str, int],
    *,
    seed: int = DEFAULT_SPLIT_SEED,
    class_presence: Mapping[str, Iterable[int]] | None = None,
) -> dict[str, list[str]]:
    """Assign each sample ID to exactly one split.

    Args:
        sample_ids: All manifest sample IDs.
        counts: Exact sizes for ``train``, ``val``, and ``test``.
        seed: Reproducible seed used by the SHA-256 ordering.
        class_presence: Optional mapping ``sample_id -> raw trainable values``.
            When supplied it must cover exactly ``sample_ids``; class-aware
            signature stratification is then used.  ``None`` selects the
            documented seeded-random fallback.

    Returns:
        Mapping from split name to an unordered list of assigned sample IDs.
    """
    seed = validate_split_seed(seed)
    ids = list(sample_ids)
    if len(ids) != len(set(ids)):
        duplicates = sorted(sid for sid, n in Counter(ids).items() if n > 1)
        raise SplitError(f"sample_ids contain duplicate IDs: {duplicates[:10]}")
    if set(counts) != set(SPLIT_NAMES):
        raise SplitError(f"counts must have keys {SPLIT_NAMES}; received {sorted(counts)}.")
    expected_total = sum(int(counts[name]) for name in SPLIT_NAMES)
    if expected_total != len(ids):
        raise SplitError(
            f"split counts sum to {expected_total} but {len(ids)} sample IDs were supplied."
        )
    if any(int(counts[name]) < 0 for name in SPLIT_NAMES):
        raise SplitError(f"split counts must be non-negative; received {counts!r}.")

    ordered_ids = sorted(ids)
    if class_presence is None:
        ordered = hashed_sample_order(ordered_ids, seed)
        assignments: dict[str, list[str]] = {}
        offset = 0
        for name in SPLIT_NAMES:
            size = int(counts[name])
            assignments[name] = ordered[offset : offset + size]
            offset += size
        return assignments

    presence_ids = set(class_presence)
    known_ids = set(ordered_ids)
    if presence_ids != known_ids:
        missing = sorted(known_ids - presence_ids)
        unknown = sorted(presence_ids - known_ids)
        raise SplitError(
            "class_presence must cover exactly the manifest sample IDs; "
            f"missing={missing[:10]}, unknown={unknown[:10]}."
        )

    groups: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for sample_id in ordered_ids:
        groups[_normalise_signature(class_presence[sample_id])].append(sample_id)

    remaining = [int(counts[name]) for name in SPLIT_NAMES]
    remaining_total = sum(remaining)
    assignments = {name: [] for name in SPLIT_NAMES}
    for signature, members in sorted(groups.items(), key=lambda item: (len(item[1]), item[0])):
        allocation = _allocate_group(len(members), remaining, remaining_total)
        ordered = hashed_sample_order(members, seed)
        offset = 0
        for index, name in enumerate(SPLIT_NAMES):
            size = allocation[index]
            assignments[name].extend(ordered[offset : offset + size])
            offset += size
            remaining[index] -= size
        remaining_total -= len(members)

    if remaining_total != 0:
        raise SplitError("Internal error: samples remained after stratified allocation.")
    return assignments


def _relative_posix(path: Path, root: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise SplitError(
            f"Path {path} is outside the repository root {root}."
        ) from exc


def load_class_presence(
    audit_path: str | Path,
    manifest_rows: Sequence[Mapping[str, Any]],
    *,
    repo_root: str | Path | None = None,
) -> tuple[dict[str, frozenset[int]], dict[str, dict[int, int]], dict[str, Any]]:
    """Read verified per-sample mask class presence from ``mask_audit.json``.

    No class presence is inferred or invented: every manifest sample must have
    an audit record whose mask path and raw value frequencies are present and
    valid.  Raw 0 is ignored and never becomes a class.

    Returns:
        ``(presence, pixel_counts, status)`` where ``presence`` maps sample ID
        to the set of raw trainable values occurring in the mask and
        ``pixel_counts`` maps sample ID to ``{raw_value: pixel_count}`` for
        values 1-4.
    """
    root = Path(repo_root).resolve() if repo_root is not None else repo_root_default()
    path = Path(audit_path)
    if not path.is_file():
        raise FileNotFoundError(f"Mask audit artifact not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            artifact = json.load(handle)
    except Exception as exc:
        raise SplitError(f"Could not parse mask audit {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(artifact, dict):
        raise SplitError("Mask audit root is not a JSON object.")
    mask_statistics = artifact.get("mask_statistics")
    if not isinstance(mask_statistics, dict) or not isinstance(mask_statistics.get("files"), list):
        raise SplitError("Mask audit is missing mask_statistics.files.")

    records: dict[str, dict[str, Any]] = {}
    duplicate_audit_ids: list[str] = []
    for record in mask_statistics["files"]:
        if not isinstance(record, dict) or not isinstance(record.get("sample_id"), str):
            raise SplitError("Mask audit file record is missing a sample_id.")
        sample_id = record["sample_id"]
        if sample_id in records:
            duplicate_audit_ids.append(sample_id)
        records[sample_id] = record
    if duplicate_audit_ids:
        raise SplitError(f"Mask audit contains duplicate sample IDs: {sorted(set(duplicate_audit_ids))[:10]}")

    presence: dict[str, frozenset[int]] = {}
    pixel_counts: dict[str, dict[int, int]] = {}
    matched_audit_ids: set[str] = set()
    for row in manifest_rows:
        sample_id = str(row["sample_id"])
        record = records.get(sample_id)
        if record is None:
            raise SplitError(f"Mask audit has no record for manifest sample {sample_id!r}.")
        expected_path = str(row["mask_path"])
        audit_path_value = str(record.get("path", "")).replace("\\", "/")
        if audit_path_value != expected_path:
            raise SplitError(
                f"Mask audit path for {sample_id!r} is {audit_path_value!r}, "
                f"expected {expected_path!r}."
            )
        hdus = record.get("hdus")
        if not isinstance(hdus, list) or not hdus:
            raise SplitError(f"Mask audit record for {sample_id!r} has no HDUs.")
        data_hdus = [hdu for hdu in hdus if isinstance(hdu, dict) and hdu.get("has_data")]
        if len(data_hdus) != 1:
            raise SplitError(
                f"Mask audit record for {sample_id!r} must have exactly one data HDU."
            )
        hdu = data_hdus[0]
        if hdu.get("integer_like") is not True:
            raise SplitError(f"Mask audit record for {sample_id!r} is not integer-like.")
        frequencies = hdu.get("raw_value_frequencies")
        if not isinstance(frequencies, list) or not frequencies:
            raise SplitError(
                f"Mask audit record for {sample_id!r} has no raw value frequencies."
            )
        shape = hdu.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in shape)
        ):
            raise SplitError(f"Mask audit record for {sample_id!r} has an invalid shape.")
        non_finite_count = hdu.get("non_finite_count", 0)
        if non_finite_count not in (0, None):
            raise SplitError(
                f"Mask audit record for {sample_id!r} reports non-finite mask pixels; "
                "class presence cannot be trusted."
            )
        values: set[int] = set()
        counts: dict[int, int] = {value: 0 for value in TRAINABLE_RAW_VALUES}
        seen_raw_values: set[int] = set()
        frequency_total = 0
        for entry in frequencies:
            if not isinstance(entry, dict):
                raise SplitError(f"Invalid frequency entry for {sample_id!r}.")
            raw_value = entry.get("value")
            pixel_count = entry.get("pixel_count")
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                raise SplitError(f"Invalid raw value for {sample_id!r}: {raw_value!r}.")
            if not float(raw_value).is_integer():
                raise SplitError(f"Non-integer raw value for {sample_id!r}: {raw_value!r}.")
            value = int(raw_value)
            if value not in (0, *TRAINABLE_RAW_VALUES):
                raise SplitError(f"Out-of-range raw value {value!r} for {sample_id!r}.")
            if value in seen_raw_values:
                raise SplitError(f"Duplicate raw value {value!r} for {sample_id!r}.")
            seen_raw_values.add(value)
            if isinstance(pixel_count, bool) or not isinstance(pixel_count, int) or pixel_count < 0:
                raise SplitError(f"Invalid pixel count for {sample_id!r}: {pixel_count!r}.")
            frequency_total += pixel_count
            if value != 0 and pixel_count > 0:
                values.add(value)
            if value != 0:
                counts[value] = int(pixel_count)
        expected_pixels = int(shape[0]) * int(shape[1])
        if frequency_total != expected_pixels:
            raise SplitError(
                f"Mask audit frequencies for {sample_id!r} sum to {frequency_total} "
                f"pixels but the mask shape {shape} requires {expected_pixels}."
            )
        presence[sample_id] = frozenset(values)
        pixel_counts[sample_id] = counts
        matched_audit_ids.add(sample_id)

    status = {
        "available": True,
        "source": _relative_posix(path, root),
        "validated_against_manifest": True,
        "manifest_sample_count": len(manifest_rows),
        "audit_mask_record_count": len(records),
        "matched_audit_record_count": len(matched_audit_ids),
        "ignored_unmatched_audit_ids": sorted(set(records) - matched_audit_ids),
        "raw_value_semantics": {
            str(value): RAW_CLASS_NAMES[value] for value in TRAINABLE_RAW_VALUES
        },
        "raw_zero_policy": "ignore; never used as a trainable class or presence bit",
    }
    return presence, pixel_counts, status


def _check(passed: bool, severity: str, **details: Any) -> dict[str, Any]:
    return {"passed": bool(passed), "severity": severity, "details": details}


def _pairwise_overlaps(groups: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    names = list(SPLIT_NAMES)
    overlaps: dict[str, list[str]] = {}
    for left_index in range(len(names)):
        for right_index in range(left_index + 1, len(names)):
            left, right = names[left_index], names[right_index]
            shared = sorted(set(groups[left]) & set(groups[right]))
            overlaps[f"{left}__{right}"] = shared
    return overlaps


def _integrity_report(
    manifest_rows: Sequence[Mapping[str, Any]],
    split_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    repo_root: Path,
    ratios: tuple[float, float, float],
) -> dict[str, Any]:
    """Compute all split integrity checks without trusting the generator."""
    manifest_by_id: dict[str, dict[str, Any]] = {}
    duplicate_manifest_ids: list[str] = []
    for row in manifest_rows:
        sample_id = str(row["sample_id"])
        if sample_id in manifest_by_id:
            duplicate_manifest_ids.append(sample_id)
        manifest_by_id[sample_id] = dict(row)
    duplicate_manifest_ids = sorted(set(duplicate_manifest_ids))

    split_ids: dict[str, list[str]] = {}
    duplicate_ids: dict[str, list[str]] = {}
    duplicate_image_paths: dict[str, list[str]] = {}
    duplicate_mask_paths: dict[str, list[str]] = {}
    non_posix_paths: list[dict[str, str]] = []
    absolute_paths: list[dict[str, str]] = []
    missing_files: list[dict[str, str]] = []
    changed_rows: list[dict[str, str]] = []
    unsorted_splits: list[str] = []

    for name in SPLIT_NAMES:
        rows = list(split_rows.get(name, []))
        ids = [str(row["sample_id"]) for row in rows]
        split_ids[name] = ids
        if ids != sorted(ids):
            unsorted_splits.append(name)
        counts = Counter(ids)
        duplicate_ids[name] = sorted(sid for sid, count in counts.items() if count > 1)

        image_paths = [str(row["image_path"]) for row in rows]
        mask_paths = [str(row["mask_path"]) for row in rows]
        duplicate_image_paths[name] = sorted(
            path for path, count in Counter(image_paths).items() if count > 1
        )
        duplicate_mask_paths[name] = sorted(
            path for path, count in Counter(mask_paths).items() if count > 1
        )

        for row in rows:
            sample_id = str(row["sample_id"])
            original = manifest_by_id.get(sample_id)
            if original is None or dict(row) != original:
                changed_rows.append({"split": name, "sample_id": sample_id})
                continue
            for field in ("image_path", "mask_path"):
                value = str(row[field])
                if "\\" in value:
                    non_posix_paths.append(
                        {"split": name, "sample_id": sample_id, "field": field, "path": value}
                    )
                if Path(value).is_absolute():
                    absolute_paths.append(
                        {"split": name, "sample_id": sample_id, "field": field, "path": value}
                    )
                    continue
                if not (repo_root / value).is_file():
                    missing_files.append(
                        {"split": name, "sample_id": sample_id, "field": field, "path": value}
                    )

    union_ids = set().union(*(set(values) for values in split_ids.values())) if split_ids else set()
    manifest_ids = set(manifest_by_id)
    missing_ids = sorted(manifest_ids - union_ids)
    unknown_ids = sorted(union_ids - manifest_ids)
    overlaps = _pairwise_overlaps(split_ids)

    path_groups: dict[str, list[str]] = {}
    for field in ("image_path",):
        path_groups[field] = [
            str(row[field]) for name in SPLIT_NAMES for row in split_rows.get(name, [])
        ]
    mask_paths_all = [
        str(row["mask_path"]) for name in SPLIT_NAMES for row in split_rows.get(name, [])
    ]
    shared_image_paths = sorted(
        path for path, count in Counter(path_groups["image_path"]).items() if count > 1
    )
    shared_mask_paths = sorted(
        path for path, count in Counter(mask_paths_all).items() if count > 1
    )
    shared_all_paths = sorted(
        path
        for path, count in Counter(path_groups["image_path"] + mask_paths_all).items()
        if count > 1
    )

    expected_counts = exact_split_counts(len(manifest_rows), ratios)
    actual_counts = {name: len(split_rows.get(name, [])) for name in SPLIT_NAMES}

    checks: dict[str, dict[str, Any]] = {
        "manifest_non_empty": _check(
            len(manifest_rows) > 0, "blocking", manifest_row_count=len(manifest_rows)
        ),
        "manifest_ids_unique": _check(
            not duplicate_manifest_ids,
            "blocking",
            duplicate_sample_ids=duplicate_manifest_ids,
        ),
        "split_ids_unique": _check(
            not any(duplicate_ids.values()),
            "blocking",
            duplicates_by_split=duplicate_ids,
        ),
        "no_split_overlap": _check(
            not any(overlaps.values()), "blocking", overlaps=overlaps
        ),
        "complete_manifest_coverage": _check(
            not missing_ids and not unknown_ids,
            "blocking",
            missing_sample_ids=missing_ids,
            unknown_sample_ids=unknown_ids,
        ),
        "rows_preserved": _check(
            not changed_rows, "blocking", changed_rows=changed_rows[:20]
        ),
        "split_sizes_match_ratios": _check(
            actual_counts == expected_counts,
            "blocking",
            expected_counts=expected_counts,
            actual_counts=actual_counts,
            manifest_row_count=len(manifest_rows),
        ),
        "no_duplicate_paths_within_split": _check(
            not any(duplicate_image_paths.values()) and not any(duplicate_mask_paths.values()),
            "blocking",
            duplicate_image_paths=duplicate_image_paths,
            duplicate_mask_paths=duplicate_mask_paths,
        ),
        "no_shared_paths_across_splits": _check(
            not shared_all_paths,
            "blocking",
            shared_image_paths=shared_image_paths,
            shared_mask_paths=shared_mask_paths,
            shared_path_count=len(shared_all_paths),
        ),
        "relative_posix_paths": _check(
            not non_posix_paths and not absolute_paths,
            "blocking",
            non_posix_paths=non_posix_paths[:20],
            absolute_paths=absolute_paths[:20],
        ),
        "all_referenced_files_exist": _check(
            not missing_files, "blocking", missing_files=missing_files[:20]
        ),
        "deterministic_ordering": _check(
            not unsorted_splits, "blocking", unsorted_splits=unsorted_splits
        ),
    }
    blocking_failures = sorted(
        name for name, check in checks.items() if check["severity"] == "blocking" and not check["passed"]
    )
    return {
        "checks": checks,
        "status": "ok" if not blocking_failures else "failed",
        "blocking_failures": blocking_failures,
        "split_sizes": actual_counts,
        "expected_split_sizes": expected_counts,
        "overlaps": overlaps,
        "missing_sample_ids": missing_ids,
        "unknown_sample_ids": unknown_ids,
    }


def _class_diagnostics(
    split_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    presence: Mapping[str, Iterable[int]] | None,
    pixel_counts: Mapping[str, Mapping[int, int]] | None,
    source_status: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return per-split sample-presence and mask-pixel diagnostics."""
    limitation = (
        "Diagnostics are sample-level class presence and mask pixel totals from "
        "the verified mask audit. Splits balance presence signatures, not "
        "individual pixel counts, so severe pixel-level imbalance persists. "
        "Raw value 0 is ignore and is excluded. No pixel-level class balance "
        "is claimed, and rare classes may be absent from a split by chance or "
        "because too few samples contain them."
    )
    if presence is None:
        return {
            "available": False,
            "reason": "No verified class-presence information was supplied.",
            "limitation": limitation,
        }

    totals: dict[str, dict[str, int]] = {
        "sample_count": len(
            {str(row["sample_id"]) for rows in split_rows.values() for row in rows}
        ),
        "raw_values": {},
    }
    for value in TRAINABLE_RAW_VALUES:
        totals["raw_values"][str(value)] = {
            "name": RAW_CLASS_NAMES[value],
            "sample_presence_count": 0,
            "pixel_count": 0,
        }

    signature_counts: dict[str, Counter[str]] = {name: Counter() for name in SPLIT_NAMES}
    for name in SPLIT_NAMES:
        for row in split_rows.get(name, []):
            sample_id = str(row["sample_id"])
            values = set(presence.get(sample_id, ()))
            signature = ",".join(str(value) for value in sorted(values))
            signature_counts[name][signature] += 1
            for value in values:
                totals["raw_values"][str(value)]["sample_presence_count"] += 1
    if pixel_counts is not None:
        for name in SPLIT_NAMES:
            for row in split_rows.get(name, []):
                sample_id = str(row["sample_id"])
                for value in TRAINABLE_RAW_VALUES:
                    totals["raw_values"][str(value)]["pixel_count"] += int(
                        pixel_counts.get(sample_id, {}).get(value, 0)
                    )
    elif presence is not None:
        totals["raw_values"] = {
            value: {key: item[key] for key in ("name", "sample_presence_count")}
            for value, item in totals["raw_values"].items()
        }

    split_reports: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        rows = list(split_rows.get(name, []))
        size = len(rows)
        class_report: dict[str, Any] = {}
        for value in TRAINABLE_RAW_VALUES:
            present = sum(
                1 for row in rows if value in set(presence.get(str(row["sample_id"]), ()))
            )
            item: dict[str, Any] = {
                "name": RAW_CLASS_NAMES[value],
                "sample_presence_count": present,
                "sample_presence_fraction": (present / size) if size else None,
            }
            if pixel_counts is not None:
                pixels = sum(
                    int(pixel_counts.get(str(row["sample_id"]), {}).get(value, 0))
                    for row in rows
                )
                item["pixel_count"] = pixels
            class_report[str(value)] = item
        split_reports[name] = {
            "row_count": size,
            "class_presence_signature_counts": dict(sorted(signature_counts[name].items())),
            "classes": class_report,
        }

    return {
        "available": True,
        "source_status": dict(source_status or {}),
        "level": "original_sample",
        "totals": totals,
        "splits": split_reports,
        "limitation": limitation,
    }


def build_split_summary(
    manifest_rows: Sequence[Mapping[str, Any]],
    split_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    manifest_path: str | Path,
    ratios: Sequence[float] = DEFAULT_SPLIT_RATIOS,
    seed: int = DEFAULT_SPLIT_SEED,
    repo_root: str | Path | None = None,
    class_presence: Mapping[str, Iterable[int]] | None = None,
    class_pixel_counts: Mapping[str, Mapping[int, int]] | None = None,
    class_source_status: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic, machine-readable split summary.

    No timestamps or machine-specific absolute paths are included.
    """
    root = Path(repo_root).resolve() if repo_root is not None else repo_root_default()
    validated_ratios = validate_split_ratios(ratios)
    validated_seed = validate_split_seed(seed)
    method = (
        "class_presence_signature_stratification"
        if class_presence is not None
        else "seeded_random_sha256"
    )
    method_rationale = (
        "Samples are grouped by the set of raw trainable mask classes actually "
        "present, verified from the mask audit. Rare signature groups are "
        "allocated first and every group is apportioned across splits using "
        "remaining-capacity largest-remainder rounding; within-group order is "
        "sha256('<seed>:<sample_id>'). This targets sample-level class presence "
        "without splitting pixels or patches and guarantees exact split sizes."
        if class_presence is not None
        else "No verified class-presence information was supplied. All samples "
        "were ordered by sha256('<seed>:<sample_id>') and allocated sequentially "
        "to the exact quotas. This is deterministic and reproducible but does "
        "not explicitly balance class presence; diagnostics are limited."
    )

    integrity = _integrity_report(
        manifest_rows, split_rows, repo_root=root, ratios=validated_ratios
    )
    total = len(manifest_rows)
    split_report: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        rows = list(split_rows.get(name, []))
        split_report[name] = {
            "row_count": len(rows),
            "sample_id_count": len({str(row["sample_id"]) for row in rows}),
            "percentage": (round(100.0 * len(rows) / total, 6) if total else 0.0),
        }

    manifest_path_value = _relative_posix(Path(manifest_path), root)
    return {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "input": {
            "manifest_path": manifest_path_value,
            "manifest_row_count": total,
            "manifest_columns": list(MANIFEST_COLUMNS),
        },
        "configuration": {
            "ratios": dict(zip(SPLIT_NAMES, validated_ratios)),
            "seed": validated_seed,
            "rounding_policy": ROUNDING_POLICY,
            "method": method,
            "method_rationale": method_rationale,
            "class_aware": class_presence is not None,
            "split_level": "original_sample",
            "pixel_or_patch_level_splitting": False,
        },
        "splits": split_report,
        "size_check": {
            "requested_ratios": dict(zip(SPLIT_NAMES, validated_ratios)),
            "expected_counts": dict(zip(SPLIT_NAMES, exact_split_counts(total, validated_ratios).values())),
            "actual_counts": {name: split_report[name]["row_count"] for name in SPLIT_NAMES},
            "counts_sum_to_manifest": sum(
                split_report[name]["row_count"] for name in SPLIT_NAMES
            )
            == total,
        },
        "integrity": integrity,
        "class_diagnostics": _class_diagnostics(
            split_rows,
            presence=class_presence,
            pixel_counts=class_pixel_counts,
            source_status=class_source_status,
        ),
        "validation": {
            "status": integrity["status"],
            "blocking_failures": integrity["blocking_failures"],
        },
    }


def write_split_summary(summary: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write deterministic UTF-8 JSON with ``\\n`` endings, sorted keys."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    output.write_text(text, encoding="utf-8", newline="\n")
    return output


def generate_splits(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    audit_path: str | Path | None = None,
    class_presence: Mapping[str, Iterable[int]] | None = None,
    class_pixel_counts: Mapping[str, Mapping[int, int]] | None = None,
    class_source_status: Mapping[str, Any] | None = None,
    seed: int = DEFAULT_SPLIT_SEED,
    ratios: Sequence[float] = DEFAULT_SPLIT_RATIOS,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Create deterministic train/val/test CSVs and a split summary.

    Args:
        manifest_path: D2 sample manifest.
        output_dir: Directory for ``train.csv``, ``val.csv``, ``test.csv``, and
            ``split_summary.json``.
        audit_path: Verified mask audit used to derive per-sample class
            presence.  If omitted, the documented seeded-random fallback is
            used and the summary records that limitation.
        class_presence: Optional caller-supplied class presence for tests.  It
            must cover exactly the manifest IDs.  Mutually exclusive with
            ``audit_path``.
        class_pixel_counts: Optional pixel counts aligned with
            ``class_presence``; used only for diagnostics.
        class_source_status: Optional provenance recorded in the summary.
        seed: Reproducible split seed.
        ratios: Train/validation/test ratios summing to 1.
        repo_root: Repository root used for relative paths and file checks.

    Returns:
        ``{"splits": {name: rows}, "summary": dict, "output_paths": {...}}``.
    """
    root = Path(repo_root).resolve() if repo_root is not None else repo_root_default()
    validated_seed = validate_split_seed(seed)
    validated_ratios = validate_split_ratios(ratios)

    rows = read_manifest(manifest_path)
    if not rows:
        raise SplitError(f"Manifest is empty: {manifest_path}")

    sample_ids = [str(row["sample_id"]) for row in rows]
    duplicates = sorted(sid for sid, count in Counter(sample_ids).items() if count > 1)
    if duplicates:
        raise SplitError(f"Manifest contains duplicate sample IDs: {duplicates[:10]}")

    problems = validate_manifest(rows, repo_root=root)
    if problems:
        raise SplitError(
            "Manifest failed reference validation; refusing to split: "
            f"{problems[:5]}"
        )

    if class_presence is not None and audit_path is not None:
        raise SplitError("Provide either class_presence or audit_path, not both.")
    if class_presence is None and audit_path is not None:
        class_presence, loaded_pixels, loaded_status = load_class_presence(
            audit_path, rows, repo_root=root
        )
        if class_pixel_counts is None:
            class_pixel_counts = loaded_pixels
        if class_source_status is None:
            class_source_status = loaded_status

    counts = exact_split_counts(len(rows), validated_ratios)
    assignments = assign_split_ids(
        sample_ids, counts, seed=validated_seed, class_presence=class_presence
    )
    rows_by_id = {str(row["sample_id"]): dict(row) for row in rows}
    split_rows = {
        name: sorted(
            (rows_by_id[sample_id] for sample_id in assignments[name]),
            key=lambda row: str(row["sample_id"]),
        )
        for name in SPLIT_NAMES
    }

    summary = build_split_summary(
        rows,
        split_rows,
        manifest_path=manifest_path,
        ratios=validated_ratios,
        seed=validated_seed,
        repo_root=root,
        class_presence=class_presence,
        class_pixel_counts=class_pixel_counts,
        class_source_status=class_source_status,
    )
    if summary["validation"]["status"] != "ok":
        raise SplitError(
            "Generated splits failed integrity validation: "
            f"{summary['validation']['blocking_failures']}"
        )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, Path] = {}
    for name in SPLIT_NAMES:
        output_paths[name] = write_manifest(split_rows[name], output / f"{name}.csv")
    output_paths["summary"] = write_split_summary(summary, output / "split_summary.json")
    return {"splits": split_rows, "summary": summary, "output_paths": output_paths}


