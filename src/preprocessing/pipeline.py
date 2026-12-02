"""E4 — explicit, reproducible composition of D3 preprocessing operations.

Fixed operation order
---------------------
``background -> asinh -> normalize -> contrast``

The order is part of the public contract (:data:`OPERATION_ORDER`).  It is
fixed because each step assumes the output domain of the previous one:
background subtraction operates on flux, asinh operates on signed flux,
normalisation maps the result to ``[0, 1]``, and CLAHE expects ``[0, 1]``.
Every step is independently enabled by supplying its config or disabled with
``None``; no hidden transformation is applied.

Experiment bundles
------------------
- **E0** ``PreprocessingConfig()`` — percentile normalisation only.
- **E1** add ``background=E1`` — background correction + normalisation.
- **E2** add ``asinh=E2`` — signed asinh + normalisation.
- **E3** add ``contrast=E3`` — normalisation + optional CLAHE.
- **E4** enable all four.

These are hypotheses for later evaluation, not claims of superiority.

Invalid pixels
--------------
The effective validity mask is the supplied D1 mask ANDed with an all-band
finiteness check.  Statistics never include invalid pixels.  After the last
operation, invalid and any remaining non-finite pixels are set to
``invalid_fill`` (default ``0.0``), and the function guarantees a fully finite
output.  ``0.0`` is deliberately the same as the lower bound of E0 output: it
is a neutral *placeholder*, not a measured flux, and must never be interpreted
as evidence of a faint structure.

The returned validity mask is computed separately and is never modified in
place.  Downstream training must use it to exclude filled pixels from the
loss and from metrics (e.g. zero their per-pixel weight, or AND it into the
target ignore mask); the filled value itself carries no information.  Masks
and labels are never touched by this module.

Reproducibility
---------------
All operations are deterministic and per-image.  No dataset-level statistics
are fitted, so validation/test data cannot influence training normalisation.
The config serialises to a stable JSON form with a SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from src.preprocessing._common import (
    PreprocessingError,
    apply_invalid_fill,
    resolve_valid_mask,
    validate_image,
)
from src.preprocessing.background import BackgroundConfig, subtract_background_image
from src.preprocessing.enhancement import (
    ClaheContrast,
    FluxAsinhStretch,
    clahe_available,
)
from src.preprocessing.normalization import NormalizationConfig, normalize_image

__all__ = [
    "OPERATION_ORDER",
    "AsinhConfig",
    "ContrastConfig",
    "PreprocessingConfig",
    "preprocess_image",
    "preprocess_sample",
]

OPERATION_ORDER: tuple[str, ...] = ("background", "asinh", "normalize", "contrast")


@dataclass(frozen=True)
class AsinhConfig:
    """E2 signed-flux asinh configuration.

    ``softening`` may be a single positive scalar or one positive scalar per
    input band.  A per-band sequence is stored explicitly because one
    softening scale is not assumed to be optimal for all five bands.
    """

    softening: float | Sequence[float] = 1.0

    def __post_init__(self) -> None:
        values = self.values()
        if not values:
            raise PreprocessingError("asinh softening must contain at least one value.")
        for value in values:
            if not (math.isfinite(value) and value > 0.0):
                raise PreprocessingError(
                    f"asinh softening values must be finite and > 0; received {value!r}."
                )

    def values(self) -> tuple[float, ...]:
        """Return softening values as a tuple."""
        if isinstance(self.softening, (int, float)):
            return (float(self.softening),)
        return tuple(float(value) for value in self.softening)

    def for_band(self, index: int, band_count: int) -> float:
        """Return the softening scale for ``band_count`` total bands."""
        values = self.values()
        if len(values) == 1:
            return values[0]
        if len(values) != band_count:
            raise PreprocessingError(
                f"asinh softening provides {len(values)} values for {band_count} bands."
            )
        return values[index]

    def to_dict(self) -> dict[str, Any]:
        values = self.values()
        return {"softening": values[0] if len(values) == 1 else list(values)}

    @classmethod
    def from_dict(cls, values: dict) -> "AsinhConfig":
        return cls(softening=values.get("softening", 1.0))


@dataclass(frozen=True)
class ContrastConfig:
    """E3 CLAHE configuration."""

    clip_limit: float = 2.0
    tile_grid_size: tuple[int, int] = (8, 8)

    def __post_init__(self) -> None:
        if not clahe_available():
            raise PreprocessingError(
                "CLAHE (E3) requires OpenCV (cv2.createCLAHE), which is not "
                "installed in this environment. No alternative algorithm is "
                "substituted. Disable contrast or install opencv-python in a "
                "later approved dependency step."
            )
        if not (math.isfinite(float(self.clip_limit)) and float(self.clip_limit) > 0.0):
            raise PreprocessingError(
                f"clip_limit must be finite and > 0; received {self.clip_limit!r}."
            )
        if len(self.tile_grid_size) != 2 or any(int(v) < 1 for v in self.tile_grid_size):
            raise PreprocessingError(
                f"tile_grid_size must be two positive integers; received {self.tile_grid_size!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_limit": float(self.clip_limit),
            "tile_grid_size": [int(self.tile_grid_size[0]), int(self.tile_grid_size[1])],
        }

    @classmethod
    def from_dict(cls, values: dict) -> "ContrastConfig":
        tile = tuple(values.get("tile_grid_size", (8, 8)))
        return cls(clip_limit=float(values.get("clip_limit", 2.0)), tile_grid_size=tile)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Reproducible E0-E4 preprocessing configuration.

    ``None`` disables an operation.  ``normalize`` defaults to E0 so that a
    bare ``PreprocessingConfig()`` is the baseline and produces ``[0, 1]``.
    """

    normalize: NormalizationConfig | None = field(default_factory=NormalizationConfig)
    background: BackgroundConfig | None = None
    asinh: AsinhConfig | None = None
    contrast: ContrastConfig | None = None
    invalid_fill: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.invalid_fill)):
            raise PreprocessingError(
                f"invalid_fill must be finite; received {self.invalid_fill!r}."
            )
        if self.contrast is not None and self.normalize is None:
            raise PreprocessingError(
                "CLAHE (contrast) requires normalisation because it expects "
                "input in [0, 1]; enable normalize or disable contrast."
            )

    def applied_operations(self) -> tuple[str, ...]:
        """Return enabled operation names in fixed execution order."""
        enabled = {
            "background": self.background is not None,
            "asinh": self.asinh is not None,
            "normalize": self.normalize is not None,
            "contrast": self.contrast is not None,
        }
        return tuple(name for name in OPERATION_ORDER if enabled[name])

    def to_dict(self) -> dict[str, Any]:
        """Return a stable, JSON/YAML-serialisable representation."""
        return {
            "operation_order": list(OPERATION_ORDER),
            "invalid_fill": float(self.invalid_fill),
            "background": None if self.background is None else self.background.to_dict(),
            "asinh": None if self.asinh is None else self.asinh.to_dict(),
            "normalize": None if self.normalize is None else self.normalize.to_dict(),
            "contrast": None if self.contrast is None else self.contrast.to_dict(),
        }

    @classmethod
    def from_dict(cls, values: dict) -> "PreprocessingConfig":
        """Rebuild a config from :meth:`to_dict` output."""
        order = values.get("operation_order", list(OPERATION_ORDER))
        if tuple(order) != OPERATION_ORDER:
            raise PreprocessingError(
                f"operation_order must be {list(OPERATION_ORDER)}; received {order!r}."
            )
        return cls(
            background=(
                None
                if values.get("background") is None
                else BackgroundConfig.from_dict(values["background"])
            ),
            asinh=None if values.get("asinh") is None else AsinhConfig.from_dict(values["asinh"]),
            normalize=(
                None
                if values.get("normalize") is None
                else NormalizationConfig.from_dict(values["normalize"])
            ),
            contrast=(
                None
                if values.get("contrast") is None
                else ContrastConfig.from_dict(values["contrast"])
            ),
            invalid_fill=float(values.get("invalid_fill", 0.0)),
        )

    def to_json(self) -> str:
        """Return deterministic JSON text."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "PreprocessingConfig":
        return cls.from_dict(json.loads(text))

    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical config JSON."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def _apply_asinh(image: torch.Tensor, config: AsinhConfig) -> torch.Tensor:
    band_count = int(image.shape[0])
    output = torch.empty_like(image)
    for index in range(band_count):
        stretch = FluxAsinhStretch(config.for_band(index, band_count))
        output[index] = stretch(image[index])
    return output


def preprocess_image(
    image: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    config: PreprocessingConfig | None = None,
    *,
    sample_id: str | None = None,
    band_indices: Sequence[int] | None = None,
    band_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the configured deterministic pipeline on one ``[C, H, W]`` image.

    The input image and validity mask are never mutated.  The returned image is
    finite ``torch.float32``.  The returned validity mask marks pixels that
    were valid in the original input and is *not* changed by fills.

    Returns:
        ``image``, ``valid_mask``, ``sample_id``, ``band_indices``,
        ``band_names``, ``channel_count``, ``config`` (dict), ``config_digest``,
        ``applied_operations``, ``statistics``, and ``invalid_fill``.
    """
    config = config or PreprocessingConfig()
    if not isinstance(config, PreprocessingConfig):
        raise TypeError(
            f"config must be PreprocessingConfig; received {type(config).__name__}."
        )
    validate_image(image)
    working = image.detach().to(dtype=torch.float32, copy=True)
    valid = resolve_valid_mask(working, valid_mask)

    statistics: dict[str, Any] = {
        "background": None,
        "asinh": None,
        "normalization": None,
        "contrast": None,
    }

    if config.background is not None:
        working, background_stats = subtract_background_image(working, valid, config.background)
        statistics["background"] = background_stats

    if config.asinh is not None:
        working = _apply_asinh(working, config.asinh)
        band_count = int(working.shape[0])
        statistics["asinh"] = [
            {"band_index": index, "softening": config.asinh.for_band(index, band_count)}
            for index in range(band_count)
        ]

    if config.normalize is not None:
        working, normalization_stats = normalize_image(working, valid, config.normalize)
        statistics["normalization"] = normalization_stats

    if config.contrast is not None:
        contrast = ClaheContrast(
            clip_limit=config.contrast.clip_limit,
            tile_grid_size=config.contrast.tile_grid_size,
        )
        working = contrast(working, valid, fill_value=config.invalid_fill)
        statistics["contrast"] = [config.contrast.to_dict()]

    working = apply_invalid_fill(working, valid, config.invalid_fill)
    if not bool(torch.isfinite(working).all()):
        raise PreprocessingError("Preprocessing produced non-finite output.")

    return {
        "image": working,
        "valid_mask": valid.clone(),
        "sample_id": sample_id,
        "band_indices": None if band_indices is None else [int(i) for i in band_indices],
        "band_names": None if band_names is None else [str(name) for name in band_names],
        "channel_count": int(working.shape[0]),
        "config": config.to_dict(),
        "config_digest": config.digest(),
        "applied_operations": list(config.applied_operations()),
        "statistics": statistics,
        "invalid_fill": float(config.invalid_fill),
    }


def preprocess_sample(
    image_result: dict[str, Any],
    mask_result: dict[str, Any] | None = None,
    config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Preprocess a D1 loader result while preserving identity and ordering.

    The D1 ``image``, ``valid_mask``, ``sample_id``, ``band_indices``, and
    ``band_names`` fields are passed through.  If a D1 mask result is supplied,
    its decoded mask is attached **unchanged** (same tensor); preprocessing
    never reads or modifies masks.
    """
    if not isinstance(image_result, dict) or "image" not in image_result:
        raise TypeError("image_result must be the dictionary returned by load_image_fits.")
    processed = preprocess_image(
        image_result["image"],
        image_result.get("valid_mask"),
        config,
        sample_id=image_result.get("sample_id"),
        band_indices=image_result.get("band_indices"),
        band_names=image_result.get("band_names"),
    )
    if mask_result is not None:
        if "mask" not in mask_result:
            raise TypeError("mask_result must be the dictionary returned by load_mask_fits.")
        processed["mask"] = mask_result["mask"]
    return processed
