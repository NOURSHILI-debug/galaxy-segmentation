"""Shared tensor validation and invalid-pixel policy for D3 preprocessing.

The helpers here contain no image-processing algorithm.  They keep the
contract identical across E0-E4:

- images are unbatched floating-point ``[C, H, W]`` tensors;
- a validity mask is a boolean ``[H, W]`` tensor where ``True`` marks a
  trustworthy astronomical observation;
- the input tensors are never mutated;
- non-finite pixels are never treated as real flux.
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "PreprocessingError",
    "all_bands_finite_mask",
    "apply_invalid_fill",
    "resolve_valid_mask",
    "validate_image",
    "validate_valid_mask",
]


class PreprocessingError(ValueError):
    """Raised when a preprocessing configuration or tensor is invalid."""


def validate_image(image: torch.Tensor, name: str = "image") -> torch.Tensor:
    """Validate an unbatched floating-point ``[C, H, W]`` image tensor."""
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; received {type(image).__name__}.")
    if not image.is_floating_point():
        raise TypeError(f"{name} must be floating-point; received dtype {image.dtype}.")
    if image.ndim != 3:
        raise ValueError(f"{name} must have shape [C, H, W]; received ndim={image.ndim}.")
    if any(int(dimension) < 1 for dimension in image.shape):
        raise ValueError(f"{name} dimensions must be positive; received {tuple(image.shape)}.")
    return image


def validate_valid_mask(valid_mask: torch.Tensor, spatial_shape: tuple[int, int]) -> None:
    """Validate a boolean ``[H, W]`` validity mask."""
    if not isinstance(valid_mask, torch.Tensor):
        raise TypeError(
            f"valid_mask must be a torch.Tensor; received {type(valid_mask).__name__}."
        )
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must be torch.bool; received {valid_mask.dtype}.")
    if tuple(valid_mask.shape) != tuple(spatial_shape):
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} != spatial shape {tuple(spatial_shape)}."
        )


def all_bands_finite_mask(image: torch.Tensor) -> torch.Tensor:
    """Return ``[H, W]`` ``True`` where *every* band is finite."""
    return torch.isfinite(image).all(dim=0)


def resolve_valid_mask(image: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    """Return the effective ``[H, W]`` validity mask without mutating inputs.

    If ``valid_mask`` is provided, a pixel is valid only where the supplied
    mask is true *and* every input band is finite.  This defensive AND means a
    caller cannot accidentally promote a NaN observation to valid data.
    """
    finite = all_bands_finite_mask(image)
    if valid_mask is None:
        return finite
    validate_valid_mask(valid_mask, tuple(image.shape[1:]))
    return valid_mask.to(torch.bool) & finite


def apply_invalid_fill(
    image: torch.Tensor,
    valid_mask: torch.Tensor,
    fill_value: float,
) -> torch.Tensor:
    """Return a finite copy with invalid/non-finite pixels set deterministically.

    ``fill_value`` is a placeholder, not a measurement.  Callers must keep the
    returned validity mask and exclude filled pixels from training and metrics.
    """
    if not math.isfinite(float(fill_value)):
        raise PreprocessingError(f"fill_value must be finite; received {fill_value!r}.")
    finite = all_bands_finite_mask(image)
    keep = valid_mask.to(torch.bool) & finite
    fill = torch.as_tensor(fill_value, dtype=image.dtype, device=image.device)
    return torch.where(keep.unsqueeze(0), image, fill)
