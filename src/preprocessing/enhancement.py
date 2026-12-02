"""Astronomical image enhancement for galaxy segmentation.

This module provides **optional, deterministic** nonlinear intensity
transforms designed for astronomical imagery.  They operate on
already-normalised ``[0, 1]`` float tensors and return ``[0, 1]`` float
tensors of the same shape and dtype.

Currently implemented
---------------------
- ``AsinhStretch`` — inverse hyperbolic sine intensity mapping on data already
  normalised to ``[0, 1]`` (used by the B3 augmentation branch).
- ``FluxAsinhStretch`` — signed-flux asinh mapping (D3 experiment E2) with an
  explicit softening scale; normally composed with E0 normalisation.
- ``ClaheContrast`` — optional CLAHE (D3 experiment E3).  Only usable when
  OpenCV is installed; otherwise construction raises a clear error and no
  alternative algorithm is substituted.  ``clahe_available()`` reports
  availability.

Tensor conventions
------------------
- ``AsinhStretch``: ``torch.float32`` in ``[0, 1]`` -> ``[0, 1]``.
- ``FluxAsinhStretch``: signed flux -> signed asinh; no ``[0, 1]`` assumption.
- ``ClaheContrast``: ``[0, 1]`` input; per-band uint8 CLAHE internally.
- Supported shapes: ``[C, H, W]`` or ``[B, C, H, W]`` (``FluxAsinhStretch``
  also accepts a single ``[H, W]`` band).
- The input tensor is **never mutated**.

Integration note
----------------
``AsinhStretch`` is applied **after** normalisation in the B3 augmentation
branch.  The D3 experiment E2 uses ``FluxAsinhStretch`` *before* E0
normalisation (see ``src/preprocessing/pipeline.py`` for the fixed order).
Random augmentation remains separate from deterministic preprocessing.
"""

from __future__ import annotations

from typing import Union

import torch


class AsinhStretch:
    r"""Inverse hyperbolic sine intensity stretch.

    Maps normalised pixel intensities ``x ∈ [0, 1]`` through:

    .. math::

        f(x) = \frac{\operatorname{asinh}(x / \beta)}
                     {\operatorname{asinh}(1 / \beta)}

    This compresses high dynamic range while preserving linearity near
    the noise floor — the standard nonlinear stretch used in professional
    astronomical imaging (Lupton et al. 2004).

    Parameters
    ----------
    beta : float
        Softness / knee parameter.  Smaller values produce a more
        aggressive stretch (higher contrast for faint structures).
        Must be strictly positive.  Recommended range: ``0.01``–``0.5``.
        Default: ``0.1``.

    Raises
    ------
    ValueError
        If *beta* is not a finite positive number.

    Examples
    --------
    >>> stretch = AsinhStretch(beta=0.1)
    >>> img = torch.rand(5, 208, 208)
    >>> enhanced = stretch(img)
    >>> assert enhanced.shape == img.shape
    >>> assert enhanced.min() >= 0.0 and enhanced.max() <= 1.0
    """

    def __init__(self, beta: float = 0.1) -> None:
        if not isinstance(beta, (int, float)):
            raise TypeError(
                f"beta must be a number; received {type(beta).__name__}."
            )
        beta = float(beta)
        if not (beta > 0 and _isfinite(beta)):
            raise ValueError(
                f"beta must be a finite positive number; received {beta}."
            )
        self._beta: float = beta
        # Pre-compute the normalisation denominator (a Python float).
        self._norm: float = float(torch.asinh(torch.tensor(1.0 / beta)))

    @property
    def beta(self) -> float:
        """The softness parameter."""
        return self._beta

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Apply the asinh stretch to *image*.

        Args:
            image: Float tensor with values in ``[0, 1]``.
                   Shape ``[C, H, W]`` or ``[B, C, H, W]``.

        Returns:
            Enhanced float32 tensor in ``[0, 1]``, same shape.

        Raises:
            TypeError:  If *image* is not a floating-point tensor.
            ValueError: If *image* has fewer than 3 dimensions.
        """
        _validate_image(image)
        # Operate on a copy — never mutate the input.
        stretched = torch.asinh(image / self._beta) / self._norm
        # Clamp to [0, 1] for numerical safety (e.g. from tiny
        # floating-point overshoot at the boundaries).
        stretched = stretched.clamp(0.0, 1.0)
        return stretched.to(dtype=torch.float32)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(beta={self._beta})"


class FluxAsinhStretch:
    r"""Signed-flux asinh stretch for E2.

    Unlike :class:`AsinhStretch`, which expects already-normalised ``[0, 1]``
    data, this transform is defined on raw (possibly negative) flux and can
    therefore be applied directly after background subtraction:

    .. math::

        f(x) = \operatorname{asinh}\!\left(\frac{x}{s}\right)

    ``s`` (``softening``) is the flux scale at which the response changes from
    approximately linear (``|x| << s``) to logarithmic (``|x| >> s``).
    It is expressed in the same units as the input flux and must be chosen
    relative to that data scale; there is no single optimal value across the
    five bands.

    The transform itself is *not* normalised to ``[0, 1]``.  E2 is therefore
    normally composed with E0 percentile normalisation (the pipeline applies
    E0 after E2), and the resulting dynamic range is documented rather than
    silently rescaled here.

    The input tensor is never mutated.  Non-finite pixels propagate as
    non-finite and are handled by the pipeline fill policy.
    """

    def __init__(self, softening: float = 1.0) -> None:
        softening = float(softening)
        if not (softening > 0.0 and _isfinite(softening)):
            raise ValueError(
                f"softening must be a finite positive number; received {softening!r}."
            )
        self._softening: float = softening

    @property
    def softening(self) -> float:
        """The flux softening scale."""
        return self._softening

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Apply ``asinh(image / softening)`` without mutating *image*.

        Accepts ``[C, H, W]`` or a single ``[H, W]`` band.  Non-finite pixels
        are propagated (not silently repaired); the pipeline owns the fill.
        """
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"Expected a torch.Tensor; received {type(image).__name__}.")
        if not image.is_floating_point():
            raise TypeError(f"Expected a floating-point tensor; received {image.dtype}.")
        if image.ndim not in (2, 3):
            raise ValueError(
                f"Expected [C, H, W] or [H, W]; received ndim={image.ndim}."
            )
        return torch.asinh(image / self._softening).to(dtype=torch.float32)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(softening={self._softening})"


def clahe_available() -> bool:
    """Return ``True`` only when OpenCV's ``cv2.createCLAHE`` is importable."""
    import importlib.util

    return importlib.util.find_spec("cv2") is not None


class ClaheContrast:
    """E3 — optional contrast-limited adaptive histogram equalisation.

    CLAHE is an image *contrast enhancement*, not a scientific background
    correction.  It is provided as a separate, explicitly optional experiment
    and must not be described as a substitute for E1.

    This build of the project does not ship an alternative CLAHE
    implementation.  If OpenCV is unavailable, constructing this class raises
    :class:`~src.preprocessing._common.PreprocessingError` instead of
    silently substituting a different algorithm.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> None:
        from src.preprocessing._common import PreprocessingError

        if not clahe_available():
            raise PreprocessingError(
                "CLAHE (E3) requires OpenCV (cv2.createCLAHE), which is not "
                "installed in this environment. D3 deliberately does not "
                "substitute another algorithm. Install opencv-python in a "
                "later, approved dependency step to enable E3."
            )
        clip_limit = float(clip_limit)
        if not (clip_limit > 0.0 and _isfinite(clip_limit)):
            raise PreprocessingError(
                f"clip_limit must be a finite positive number; received {clip_limit!r}."
            )
        if (
            len(tile_grid_size) != 2
            or int(tile_grid_size[0]) < 1
            or int(tile_grid_size[1]) < 1
        ):
            raise PreprocessingError(
                f"tile_grid_size must be two positive integers; received {tile_grid_size!r}."
            )
        self._clip_limit = clip_limit
        self._tile_grid_size = (int(tile_grid_size[0]), int(tile_grid_size[1]))

    @property
    def clip_limit(self) -> float:
        return self._clip_limit

    @property
    def tile_grid_size(self) -> tuple[int, int]:
        return self._tile_grid_size

    def __call__(
        self,
        image: torch.Tensor,
        valid_mask: torch.Tensor,
        fill_value: float = 0.0,
    ) -> torch.Tensor:
        """Apply CLAHE per band to a ``[C, H, W]`` tensor already in ``[0, 1]``.

        Invalid pixels are temporarily filled with the band's valid median so
        they do not create artificial histogram spikes, then restored to
        ``fill_value``.
        """
        import cv2
        import numpy as np

        from src.preprocessing._common import PreprocessingError, validate_image

        validate_image(image)
        if valid_mask.shape != image.shape[1:]:
            raise PreprocessingError(
                f"valid_mask shape {tuple(valid_mask.shape)} != image spatial shape "
                f"{tuple(image.shape[1:])}."
            )
        if not (image.min() >= 0.0 and image.max() <= 1.0):
            raise PreprocessingError(
                "CLAHE expects input in [0, 1]; received "
                f"[{float(image.min()):.4f}, {float(image.max()):.4f}]."
            )

        engine = cv2.createCLAHE(
            clipLimit=self._clip_limit,
            tileGridSize=self._tile_grid_size,
        )
        output = torch.empty_like(image)
        for index in range(image.shape[0]):
            band = image[index]
            usable = valid_mask & torch.isfinite(band)
            if not bool(usable.any()):
                output[index] = fill_value
                continue
            median = float(band[usable].median().item())
            prepared = torch.where(usable, band, torch.as_tensor(median, dtype=band.dtype))
            quantised = (
                torch.clamp(prepared, 0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
            )
            enhanced = engine.apply(np.ascontiguousarray(quantised))
            restored = torch.from_numpy(enhanced).to(dtype=image.dtype).div_(255.0)
            output[index] = torch.where(
                usable, restored, torch.as_tensor(fill_value, dtype=image.dtype)
            )
        return output

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(clip_limit={self._clip_limit}, "
            f"tile_grid_size={self._tile_grid_size})"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _isfinite(x: float) -> bool:
    """Return True if *x* is finite (not NaN, not ±inf)."""
    import math
    return math.isfinite(x)


def _validate_image(image: torch.Tensor) -> None:
    """Shared validation for enhancement inputs."""
    if not isinstance(image, torch.Tensor):
        raise TypeError(
            f"Expected a torch.Tensor; received {type(image).__name__}."
        )
    if not image.is_floating_point():
        raise TypeError(
            f"Image must be a floating-point tensor; got dtype={image.dtype}."
        )
    if image.ndim < 3:
        raise ValueError(
            f"Image must have at least 3 dimensions [C, H, W] or "
            f"[B, C, H, W]; got ndim={image.ndim}."
        )
    if not torch.isfinite(image).all():
        raise ValueError(
            "Image contains non-finite values (NaN or Inf); invalid pixels "
            "must be masked or zeroed before enhancement."
        )
    eps = 1e-6
    if (image < -eps).any() or (image > 1.0 + eps).any():
        raise ValueError(
            f"Image values must be normalized in [0, 1]; "
            f"got min={image.min().item():.4f}, max={image.max().item():.4f}."
        )
