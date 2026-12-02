"""E0 — robust per-band intensity normalisation.

Astronomical flux distributions are heavy-tailed: a few bright stars or galaxy
cores can be orders of magnitude brighter than the faint structures of
interest, and sky-subtracted pixels may legitimately be negative.  A plain
min-max rescale would therefore be dominated by outliers.  This module
implements *percentile clipping followed by min-max scaling*, independently
for every band.

Formula
-------
For the finite, valid pixels of one band ``x``::

    lo  = percentile(x, lower_percentile)
    hi  = percentile(x, upper_percentile)
    y   = (clamp(x, lo, hi) - lo) / (hi - lo)

``y`` is finite and lies in ``[0, 1]``.  When ``hi <= lo`` (a constant band)
the band maps to zeros.  Non-finite pixels are ignored while estimating
``lo``/``hi`` and are left non-finite here; the pipeline is responsible for
the final deterministic fill.

Parameter meanings
------------------
``lower_percentile`` / ``upper_percentile``
    Percentiles of the *valid* band pixels used as the robust intensity
    window.  The lower percentile is deliberately above 0 so that negative
    sky noise is clipped symmetrically enough to keep faint structures,
    while the upper percentile rejects the extreme bright tail.  Both are
    explicit and configurable; there is no universally optimal pair.

No dataset-wide statistics are fitted here: every band is normalised using
only its own pixels from the current image.  Validation/test data therefore
cannot leak into a training-time parameter estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.preprocessing._common import PreprocessingError, validate_image

__all__ = [
    "DEFAULT_LOWER_PERCENTILE",
    "DEFAULT_UPPER_PERCENTILE",
    "NormalizationConfig",
    "normalize_band",
    "normalize_image",
]

DEFAULT_LOWER_PERCENTILE = 0.5
DEFAULT_UPPER_PERCENTILE = 99.5


@dataclass(frozen=True)
class NormalizationConfig:
    """Configuration for E0 robust percentile normalisation.

    Attributes:
        lower_percentile: Lower clip percentile in ``[0, 100)``.
        upper_percentile: Upper clip percentile in ``(0, 100]``; must be
            strictly greater than ``lower_percentile``.
    """

    lower_percentile: float = DEFAULT_LOWER_PERCENTILE
    upper_percentile: float = DEFAULT_UPPER_PERCENTILE

    def __post_init__(self) -> None:
        lower = float(self.lower_percentile)
        upper = float(self.upper_percentile)
        if not (0.0 <= lower < 100.0):
            raise PreprocessingError(
                f"lower_percentile must be in [0, 100); received {lower!r}."
            )
        if not (0.0 < upper <= 100.0):
            raise PreprocessingError(
                f"upper_percentile must be in (0, 100]; received {upper!r}."
            )
        if upper <= lower:
            raise PreprocessingError(
                "upper_percentile must be strictly greater than lower_percentile; "
                f"received {lower!r} and {upper!r}."
            )

    def to_dict(self) -> dict[str, float]:
        """Return a JSON/YAML-serialisable representation."""
        return {
            "lower_percentile": float(self.lower_percentile),
            "upper_percentile": float(self.upper_percentile),
        }

    @classmethod
    def from_dict(cls, values: dict) -> "NormalizationConfig":
        """Build a config from ``to_dict`` output."""
        return cls(
            lower_percentile=float(values.get("lower_percentile", DEFAULT_LOWER_PERCENTILE)),
            upper_percentile=float(values.get("upper_percentile", DEFAULT_UPPER_PERCENTILE)),
        )


def _percentile(values: torch.Tensor, percentile: float) -> float:
    """Return one percentile of a non-empty 1-D finite tensor."""
    return float(torch.quantile(values.to(torch.float64), percentile / 100.0).item())


def normalize_band(
    band: torch.Tensor,
    valid: torch.Tensor,
    config: NormalizationConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Normalise a single ``[H, W]`` band using valid finite pixels.

    Args:
        band: ``[H, W]`` floating-point flux.  May contain non-finite values.
        valid: ``[H, W]`` boolean mask selecting trustworthy pixels.
        config: Normalisation configuration.

    Returns:
        ``(normalised_band, statistics)`` where non-finite/invalid pixels in
        the output are ``0.0`` and ``statistics`` records the percentile
        window actually used.
    """
    if band.ndim != 2:
        raise PreprocessingError(f"band must be [H, W]; received {tuple(band.shape)}.")
    if valid.shape != band.shape:
        raise PreprocessingError(
            f"valid mask shape {tuple(valid.shape)} != band shape {tuple(band.shape)}."
        )

    usable = valid & torch.isfinite(band)
    selected = band[usable]
    if selected.numel() == 0:
        stats = {
            "lower": 0.0,
            "upper": 0.0,
            "pixel_count": 0,
            "degenerate": 1.0,
        }
        return torch.zeros_like(band), stats

    lower = _percentile(selected, config.lower_percentile)
    upper = _percentile(selected, config.upper_percentile)
    degenerate = upper <= lower
    if degenerate:
        stats = {
            "lower": lower,
            "upper": upper,
            "pixel_count": int(selected.numel()),
            "degenerate": 1.0,
        }
        return torch.zeros_like(band), stats

    finite = torch.isfinite(band)
    clipped = torch.clamp(torch.nan_to_num(band, nan=lower, posinf=upper, neginf=lower), lower, upper)
    normalised = (clipped - lower) / (upper - lower)
    normalised = torch.where(finite, normalised, torch.zeros_like(normalised))
    return normalised, {
        "lower": lower,
        "upper": upper,
        "pixel_count": int(selected.numel()),
        "degenerate": 0.0,
    }


def normalize_image(
    image: torch.Tensor,
    valid_mask: torch.Tensor,
    config: NormalizationConfig | None = None,
) -> tuple[torch.Tensor, list[dict[str, float]]]:
    """Apply E0 independently to every ``[C, H, W]`` band.

    The input tensor is never mutated.
    """
    config = config or NormalizationConfig()
    validate_image(image)
    if valid_mask.shape != image.shape[1:]:
        raise PreprocessingError(
            f"valid mask shape {tuple(valid_mask.shape)} != image spatial shape "
            f"{tuple(image.shape[1:])}."
        )
    bands: list[torch.Tensor] = []
    statistics: list[dict[str, float]] = []
    for index in range(image.shape[0]):
        band, stats = normalize_band(image[index], valid_mask, config)
        stats["band_index"] = float(index)
        bands.append(band)
        statistics.append(stats)
    return torch.stack(bands, dim=0), statistics
