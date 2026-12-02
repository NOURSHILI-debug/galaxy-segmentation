"""E1 — astronomy-aware background estimation and subtraction.

Real survey images contain a spatially varying sky/background level produced
by zodiacal light, scattered light, and instrumental effects.  Subtracting a
single global median would bias faint extended structures, so this module
estimates the background on a coarse spatial grid and interpolates it smoothly
between grid nodes.

Estimator
---------
``grid_median`` (default)
    For each cell of a ``grid_size x grid_size`` grid, take the median of the
    valid finite pixels in that cell.
``grid_sigma_clipped_median``
    The same grid, but each cell's median is computed after iterative
    sigma-clipping (median absolute deviation), which further suppresses
    bright sources before the background level is estimated.

The coarse grid is upsampled to the full image with bilinear interpolation.
Cells with too few valid pixels fall back to the whole-image median.

Edge behaviour and limitations
------------------------------
- Bilinear interpolation extrapolates the coarse grid to the image border;
  there is no padding of the data itself.
- A background model on a ``g x g`` grid can only represent structures larger
  than one cell.  Faint, very extended emission on the scale of the grid is
  partly absorbed into the model.  ``grid_size`` is therefore an explicit
  scientific trade-off, not a free parameter.
- Invalid/NaN pixels never contribute to cell statistics.
- The operation is independently switchable so E0 and E1 can be compared.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.preprocessing._common import PreprocessingError, validate_image

__all__ = [
    "BACKGROUND_METHODS",
    "BackgroundConfig",
    "estimate_background_band",
    "subtract_background_image",
]

BACKGROUND_METHODS: tuple[str, ...] = ("grid_median", "grid_sigma_clipped_median")


@dataclass(frozen=True)
class BackgroundConfig:
    """Configuration for E1 background correction.

    Attributes:
        method: One of :data:`BACKGROUND_METHODS`.
        grid_size: Number of background cells per spatial axis (>= 1).
        n_sigma: Clipping threshold in robust standard deviations.  Only used
            by ``grid_sigma_clipped_median``.
        max_iterations: Maximum clipping iterations.  Only used by
            ``grid_sigma_clipped_median``.
        min_pixels_per_cell: A cell with fewer valid pixels than this falls
            back to the whole-image statistic.
    """

    method: str = "grid_median"
    grid_size: int = 4
    n_sigma: float = 3.0
    max_iterations: int = 5
    min_pixels_per_cell: int = 10

    def __post_init__(self) -> None:
        if self.method not in BACKGROUND_METHODS:
            raise PreprocessingError(
                f"Unknown background method {self.method!r}; expected one of {BACKGROUND_METHODS}."
            )
        if int(self.grid_size) < 1:
            raise PreprocessingError(f"grid_size must be >= 1; received {self.grid_size!r}.")
        if not float(self.n_sigma) > 0.0:
            raise PreprocessingError(f"n_sigma must be > 0; received {self.n_sigma!r}.")
        if int(self.max_iterations) < 1:
            raise PreprocessingError(
                f"max_iterations must be >= 1; received {self.max_iterations!r}."
            )
        if int(self.min_pixels_per_cell) < 1:
            raise PreprocessingError(
                f"min_pixels_per_cell must be >= 1; received {self.min_pixels_per_cell!r}."
            )

    def to_dict(self) -> dict:
        """Return a JSON/YAML-serialisable representation."""
        return {
            "method": self.method,
            "grid_size": int(self.grid_size),
            "n_sigma": float(self.n_sigma),
            "max_iterations": int(self.max_iterations),
            "min_pixels_per_cell": int(self.min_pixels_per_cell),
        }

    @classmethod
    def from_dict(cls, values: dict) -> "BackgroundConfig":
        """Build a config from ``to_dict`` output."""
        return cls(
            method=str(values.get("method", "grid_median")),
            grid_size=int(values.get("grid_size", 4)),
            n_sigma=float(values.get("n_sigma", 3.0)),
            max_iterations=int(values.get("max_iterations", 5)),
            min_pixels_per_cell=int(values.get("min_pixels_per_cell", 10)),
        )


def _sigma_clipped_median(values: torch.Tensor, n_sigma: float, max_iterations: int) -> float:
    """Return a sigma-clipped median of a 1-D finite tensor."""
    working = values.to(torch.float64)
    median = float(torch.median(working).item())
    for _ in range(max_iterations):
        mad = float(torch.median(torch.abs(working - median)).item())
        sigma = 1.4826 * mad
        if not sigma > 0.0:
            break
        keep = torch.abs(working - median) <= n_sigma * sigma
        if bool(keep.all()) or int(keep.sum().item()) < 2:
            break
        working = working[keep]
        median = float(torch.median(working).item())
    return median


def _cell_statistic(values: torch.Tensor, config: BackgroundConfig) -> float:
    if config.method == "grid_sigma_clipped_median":
        return _sigma_clipped_median(values, config.n_sigma, config.max_iterations)
    return float(torch.median(values.to(torch.float64)).item())


def estimate_background_band(
    band: torch.Tensor,
    valid: torch.Tensor,
    config: BackgroundConfig | None = None,
) -> torch.Tensor:
    """Estimate a smooth ``[H, W]`` background for one band.

    Only finite, valid pixels contribute.  The result is always finite.
    """
    config = config or BackgroundConfig()
    if band.ndim != 2:
        raise PreprocessingError(f"band must be [H, W]; received {tuple(band.shape)}.")
    if valid.shape != band.shape:
        raise PreprocessingError(
            f"valid mask shape {tuple(valid.shape)} != band shape {tuple(band.shape)}."
        )

    height, width = band.shape
    usable = valid & torch.isfinite(band)
    selected = band[usable]
    if selected.numel() == 0:
        return torch.zeros_like(band)

    global_statistic = _cell_statistic(selected, config)
    cells = max(1, min(int(config.grid_size), int(height), int(width)))
    rows = (torch.arange(height, device=band.device) * cells) // height
    columns = (torch.arange(width, device=band.device) * cells) // width
    cell_y = rows.view(-1, 1).expand(height, width)
    cell_x = columns.view(1, -1).expand(height, width)
    cell_index = cell_y * cells + cell_x

    grid_values = torch.full((cells * cells,), global_statistic, dtype=torch.float64)
    for cell in range(cells * cells):
        cell_mask = usable & (cell_index == cell)
        values = band[cell_mask]
        if int(values.numel()) >= int(config.min_pixels_per_cell):
            grid_values[cell] = _cell_statistic(values, config)

    coarse = grid_values.reshape(1, 1, cells, cells).to(dtype=band.dtype, device=band.device)
    if cells == 1:
        return torch.full_like(band, float(coarse.item()))
    background = F.interpolate(
        coarse,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return background.reshape(height, width)


def subtract_background_image(
    image: torch.Tensor,
    valid_mask: torch.Tensor,
    config: BackgroundConfig | None = None,
) -> tuple[torch.Tensor, list[dict[str, float]]]:
    """Subtract a per-band estimated background from ``[C, H, W]`` flux.

    The input tensor is never mutated.  Non-finite pixels remain non-finite
    until the pipeline applies its deterministic fill policy.
    """
    config = config or BackgroundConfig()
    validate_image(image)
    if valid_mask.shape != image.shape[1:]:
        raise PreprocessingError(
            f"valid mask shape {tuple(valid_mask.shape)} != image spatial shape "
            f"{tuple(image.shape[1:])}."
        )

    bands: list[torch.Tensor] = []
    statistics: list[dict[str, float]] = []
    for index in range(image.shape[0]):
        band = image[index]
        background = estimate_background_band(band, valid_mask, config)
        bands.append(band - background)
        statistics.append(
            {
                "band_index": float(index),
                "background_median": float(torch.median(background).item()),
                "background_minimum": float(background.min().item()),
                "background_maximum": float(background.max().item()),
            }
        )
    return torch.stack(bands, dim=0), statistics
