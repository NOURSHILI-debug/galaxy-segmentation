"""D6 ignore-aware segmentation losses.

All losses operate on raw logits ``[B,C,H,W]`` and integer targets
``[B,H,W]`` with trainable class IDs ``{0..C-1}`` and ignore label
``255``.  A boolean ``valid_mask`` ``[B,H,W]`` marks pixels whose image
observations are trustworthy (D1/D5 contract).  The effective pixel set is::

    effective_valid = valid_mask & (target != ignore_index)

Invalid/ignore pixels never contribute to loss, normalization, or class
statistics.  Inputs are never mutated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from src.data.mask_decoder import IGNORE_INDEX, NUM_CLASSES, TRAINING_ID_TO_CLASS_NAME

__all__ = [
    "LossResult",
    "SegmentationLossConfig",
    "build_loss",
    "combined_segmentation_loss",
    "compute_class_weights_from_counts",
    "dice_loss",
    "effective_valid_mask",
    "ignore_aware_cross_entropy",
    "focal_loss",
    "tversky_loss",
]


class LossConfigError(ValueError):
    """Raised for invalid loss configuration or inputs."""


@dataclass(frozen=True)
class SegmentationLossConfig:
    """Serializable configuration for D6 losses."""

    num_classes: int = NUM_CLASSES
    ignore_index: int = IGNORE_INDEX
    ce_weight: float = 1.0
    dice_weight: float = 1.0
    dice_smooth: float = 1e-6
    class_weights: tuple[float, ...] | None = None
    dice_present_only: bool = True
    all_invalid_loss: str = "error"  # "error" | "zero"
    loss_type: str = "ce_dice"  # "ce_dice" | "focal_dice" | "tversky_ce" | "combined"
    focal_gamma: float = 2.0
    focal_alpha: float | tuple[float, ...] | None = None
    focal_present_only: bool = True
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7
    tversky_present_only: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.num_classes, bool) or int(self.num_classes) < 1:
            raise LossConfigError(f"num_classes must be >= 1; got {self.num_classes!r}.")
        if isinstance(self.ignore_index, bool) or int(self.ignore_index) < 0:
            raise LossConfigError(f"ignore_index must be >= 0; got {self.ignore_index!r}.")
        if int(self.ignore_index) < int(self.num_classes):
            raise LossConfigError("ignore_index must be outside trainable class range.")
        for name, value in ("ce_weight", self.ce_weight), ("dice_weight", self.dice_weight):
            if not isinstance(value, (int, float)) or not torch.isfinite(torch.tensor(float(value))):
                raise LossConfigError(f"{name} must be finite; got {value!r}.")
            if float(value) < 0.0:
                raise LossConfigError(f"{name} must be >= 0; got {value!r}.")
        if float(self.ce_weight) == 0.0 and float(self.dice_weight) == 0.0:
            raise LossConfigError("At least one of ce_weight/dice_weight must be > 0.")
        if not isinstance(self.dice_smooth, (int, float)) or float(self.dice_smooth) <= 0.0:
            raise LossConfigError(
                f"dice_smooth must be > 0; got {self.dice_smooth!r}."
            )
        if self.all_invalid_loss not in {"error", "zero"}:
            raise LossConfigError(
                "all_invalid_loss must be 'error' or 'zero'; "
                f"got {self.all_invalid_loss!r}."
            )
        if self.class_weights is not None:
            if len(self.class_weights) != int(self.num_classes):
                raise LossConfigError(
                    f"class_weights length {len(self.class_weights)} != num_classes {self.num_classes}."
                )
            for i, weight in enumerate(self.class_weights):
                if not isinstance(weight, (int, float)) or not torch.isfinite(torch.tensor(float(weight))):
                    raise LossConfigError(f"class_weights[{i}] must be finite; got {weight!r}.")
                if float(weight) < 0.0:
                    raise LossConfigError(f"class_weights[{i}] must be >= 0; got {weight!r}.")
        if not isinstance(self.focal_gamma, (int, float)) or float(self.focal_gamma) < 0.0:
            raise LossConfigError(f"focal_gamma must be >= 0; got {self.focal_gamma!r}.")
        if not torch.isfinite(torch.tensor(float(self.focal_gamma))):
            raise LossConfigError(f"focal_gamma must be finite; got {self.focal_gamma!r}.")
        if not isinstance(self.tversky_alpha, (int, float)) or float(self.tversky_alpha) < 0.0:
            raise LossConfigError(f"tversky_alpha must be >= 0; got {self.tversky_alpha!r}.")
        if not isinstance(self.tversky_beta, (int, float)) or float(self.tversky_beta) < 0.0:
            raise LossConfigError(f"tversky_beta must be >= 0; got {self.tversky_beta!r}.")
        if not torch.isfinite(torch.tensor(float(self.tversky_alpha))) or not torch.isfinite(torch.tensor(float(self.tversky_beta))):
            raise LossConfigError("tversky_alpha and tversky_beta must be finite.")
        if self.focal_alpha is not None:
            if isinstance(self.focal_alpha, (list, tuple)):
                if len(self.focal_alpha) != int(self.num_classes):
                    raise LossConfigError(
                        f"focal_alpha length {len(self.focal_alpha)} != num_classes {self.num_classes}."
                    )
                for value in self.focal_alpha:
                    if not isinstance(value, (int, float)) or not torch.isfinite(torch.tensor(float(value))) or float(value) < 0:
                        raise LossConfigError("focal_alpha values must be finite and >= 0.")
            elif not isinstance(self.focal_alpha, (int, float)) or not torch.isfinite(torch.tensor(float(self.focal_alpha))) or float(self.focal_alpha) < 0:
                raise LossConfigError("focal_alpha must be a finite non-negative scalar or tuple.")


@dataclass
class LossResult:
    """Scalar total loss and named components."""

    total: torch.Tensor
    components: dict[str, torch.Tensor]
    effective_pixels: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "components": dict(self.components),
            "effective_pixels": self.effective_pixels,
        }


def _validate_inputs(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    *,
    num_classes: int,
    ignore_index: int,
) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
        raise LossConfigError(
            f"logits must be a 4D tensor [B,C,H,W]; got {type(logits).__name__} {getattr(logits, 'shape', None)}."
        )
    if not isinstance(target, torch.Tensor) or target.ndim != 3:
        raise LossConfigError(
            f"target must be a 3D tensor [B,H,W]; got {type(target).__name__} {getattr(target, 'shape', None)}."
        )
    if logits.shape[0] != target.shape[0] or logits.shape[2:] != target.shape[1:]:
        raise LossConfigError(
            f"logits shape {tuple(logits.shape)} incompatible with target shape {tuple(target.shape)}."
        )
    if logits.shape[1] != int(num_classes):
        raise LossConfigError(
            f"logits channels {logits.shape[1]} != num_classes {num_classes}."
        )
    if not torch.is_floating_point(logits):
        raise LossConfigError("logits must be floating point.")
    if not torch.isfinite(logits).all():
        raise LossConfigError("logits contain non-finite values.")
    if target.dtype not in (torch.int64, torch.int32, torch.int16, torch.uint8, torch.int8):
        raise LossConfigError(f"target must be integer dtype; got {target.dtype}.")

    target_i64 = target.to(torch.int64)
    allowed = (target_i64 == int(ignore_index)) | (
        (target_i64 >= 0) & (target_i64 < int(num_classes))
    )
    if not bool(allowed.all()):
        bad = torch.unique(target_i64[~allowed]).detach().cpu().tolist()
        raise LossConfigError(
            f"target contains unsupported values {bad}; expected 0..{num_classes - 1} or {ignore_index}."
        )

    if valid_mask is None:
        return torch.ones_like(target_i64, dtype=torch.bool)
    if not isinstance(valid_mask, torch.Tensor) or valid_mask.ndim != 3:
        raise LossConfigError(
            f"valid_mask must be a 3D tensor [B,H,W]; got {type(valid_mask).__name__} {getattr(valid_mask, 'shape', None)}."
        )
    if tuple(valid_mask.shape) != tuple(target.shape):
        raise LossConfigError(
            f"valid_mask shape {tuple(valid_mask.shape)} != target shape {tuple(target.shape)}."
        )
    if valid_mask.dtype != torch.bool:
        raise LossConfigError(f"valid_mask must be bool; got {valid_mask.dtype}.")
    return valid_mask


def effective_valid_mask(
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Return ``valid_mask & (target != ignore_index)``."""
    if not isinstance(target, torch.Tensor) or target.ndim != 3:
        raise LossConfigError("target must be [B,H,W].")
    if valid_mask is None:
        vm = torch.ones_like(target, dtype=torch.bool)
    else:
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
            raise LossConfigError("valid_mask must be a bool tensor.")
        if tuple(valid_mask.shape) != tuple(target.shape):
            raise LossConfigError("valid_mask shape must match target shape.")
        vm = valid_mask
    return vm & (target.to(torch.int64) != int(ignore_index))


def _handle_no_valid(
    logits: torch.Tensor,
    *,
    policy: str,
    name: str,
) -> torch.Tensor:
    if policy == "zero":
        return logits.sum() * 0.0
    raise LossConfigError(f"{name}: no effective valid pixels in batch.")


def _class_weight_tensor(
    class_weights: tuple[float, ...] | None,
    *,
    num_classes: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if class_weights is None:
        return None
    return torch.as_tensor(class_weights, device=device, dtype=dtype)


def ignore_aware_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    class_weights: tuple[float, ...] | None = None,
    all_invalid: str = "error",
) -> torch.Tensor:
    """Cross-entropy over effective valid pixels only.

    Invalid pixels are remapped to ``ignore_index`` before calling
    ``torch.nn.functional.cross_entropy`` so they do not contribute even when
    their filled image values produced logits.  Raw logits are expected.
    """
    vm = _validate_inputs(
        logits, target, valid_mask, num_classes=num_classes, ignore_index=ignore_index
    )
    eff = vm & (target.to(torch.int64) != int(ignore_index))
    if int(eff.sum().item()) == 0:
        return _handle_no_valid(logits, policy=all_invalid, name="cross_entropy")

    safe_target = target.to(torch.int64).clone()
    safe_target[~eff] = int(ignore_index)
    weight = _class_weight_tensor(
        class_weights, num_classes=num_classes, device=logits.device, dtype=logits.dtype
    )
    loss = F.cross_entropy(
        logits,
        safe_target,
        weight=weight,
        ignore_index=int(ignore_index),
        reduction="mean",
    )
    if not torch.isfinite(loss):
        raise LossConfigError("cross_entropy produced non-finite loss.")
    return loss


def dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    smooth: float = 1e-6,
    class_weights: tuple[float, ...] | None = None,
    present_only: bool = True,
    all_invalid: str = "error",
) -> torch.Tensor:
    """Multiclass soft Dice loss over effective valid pixels.

    For class ``c`` with probability ``p_c`` and one-hot target ``y_c``:
    ``Dice_c = (2 * sum(p_c*y_c) + s) / (sum(p_c) + sum(y_c) + s)``.
    Loss is ``1 - mean(Dice_c)`` over selected classes.

    ``present_only=True`` averages over classes with positive target support
    in the effective valid set.  Classes absent from GT contribute neither to
    numerator nor denominator, avoiding an undefined 0/0-like reward.
    """
    vm = _validate_inputs(
        logits, target, valid_mask, num_classes=num_classes, ignore_index=ignore_index
    )
    if not isinstance(smooth, (int, float)) or float(smooth) <= 0.0:
        raise LossConfigError(f"smooth must be > 0; got {smooth!r}.")

    eff = vm & (target.to(torch.int64) != int(ignore_index))
    if int(eff.sum().item()) == 0:
        return _handle_no_valid(logits, policy=all_invalid, name="dice_loss")

    probs = torch.softmax(logits, dim=1)
    probs = probs * eff.unsqueeze(1).to(probs.dtype)
    safe_target = target.to(torch.int64).clone()
    safe_target[~eff] = 0
    one_hot = F.one_hot(safe_target, num_classes=int(num_classes)).permute(0, 3, 1, 2)
    one_hot = one_hot.to(probs.dtype) * eff.unsqueeze(1).to(probs.dtype)

    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dim=dims)
    pred_sum = probs.sum(dim=dims)
    target_sum = one_hot.sum(dim=dims)
    dice = (2.0 * intersection + float(smooth)) / (pred_sum + target_sum + float(smooth))

    if present_only:
        selected = target_sum > 0
    else:
        selected = torch.ones_like(target_sum, dtype=torch.bool)
    if not bool(selected.any()):
        return _handle_no_valid(logits, policy=all_invalid, name="dice_loss")

    if class_weights is None:
        loss = 1.0 - dice[selected].mean()
    else:
        weights = _class_weight_tensor(
            class_weights, num_classes=num_classes, device=logits.device, dtype=logits.dtype
        )
        assert weights is not None
        weights = weights[selected]
        weights = weights / weights.sum().clamp_min(1e-12)
        loss = 1.0 - (dice[selected] * weights).sum()

    if not torch.isfinite(loss):
        raise LossConfigError("dice_loss produced non-finite loss.")
    return loss


def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    gamma: float = 2.0,
    alpha: float | list[float] | tuple[float, ...] | None = None,
    smooth: float = 1e-12,
    present_only: bool = True,
    all_invalid: str = "error",
) -> torch.Tensor:
    """Multiclass focal loss over effective valid pixels.

    ``present_only=True`` averages class-local means over classes present in
    the effective target; ``False`` averages all effective pixels directly.
    """
    vm = _validate_inputs(
        logits, target, valid_mask, num_classes=num_classes, ignore_index=ignore_index
    )
    target_i64 = target.to(torch.int64)
    eff = vm & (target_i64 != int(ignore_index))
    if int(eff.sum().item()) == 0:
        return _handle_no_valid(logits, policy=all_invalid, name="focal_loss")
    if not isinstance(gamma, (int, float)) or float(gamma) < 0.0 or not torch.isfinite(torch.tensor(float(gamma))):
        raise LossConfigError(f"gamma must be finite and >= 0; got {gamma!r}.")
    if not isinstance(smooth, (int, float)) or float(smooth) <= 0.0:
        raise LossConfigError(f"smooth must be > 0; got {smooth!r}.")

    # Ignore/invalid positions are remapped only for gather operations.
    # They remain excluded by eff and contribute neither loss nor gradient.
    safe_target = target_i64.clone()
    safe_target[~eff] = 0

    probs = torch.softmax(logits, dim=1)
    target_probs = probs.gather(1, safe_target.unsqueeze(1)).squeeze(1).clamp_min(float(smooth))
    target_log_probs = torch.log(target_probs)
    focal_modulation = (1.0 - target_probs).clamp_min(0.0).pow(float(gamma))

    if alpha is not None:
        if isinstance(alpha, (list, tuple)):
            if len(alpha) != num_classes:
                raise LossConfigError(f"alpha length {len(alpha)} != num_classes {num_classes}.")
            alpha_values = torch.as_tensor(alpha, dtype=logits.dtype, device=logits.device)
            if not torch.isfinite(alpha_values).all() or bool((alpha_values < 0).any()):
                raise LossConfigError("alpha values must be finite and >= 0.")
            alpha_per_pixel = alpha_values[safe_target]
        else:
            if not isinstance(alpha, (int, float)) or not torch.isfinite(torch.tensor(float(alpha))) or float(alpha) < 0:
                raise LossConfigError(f"alpha must be a finite non-negative scalar or tuple; got {alpha!r}.")
            alpha_per_pixel = torch.as_tensor(float(alpha), dtype=logits.dtype, device=logits.device)
    else:
        alpha_per_pixel = torch.ones_like(safe_target, dtype=logits.dtype)

    loss_map = -alpha_per_pixel * focal_modulation * target_log_probs
    loss_map = loss_map * eff.to(loss_map.dtype)

    if present_only:
        loss_per_class = []
        for c in range(num_classes):
            class_mask = eff & (target_i64 == c)
            if bool(class_mask.any()):
                loss_per_class.append(loss_map[class_mask].mean())
        if not loss_per_class:
            return _handle_no_valid(logits, policy=all_invalid, name="focal_loss")
        loss = torch.stack(loss_per_class).mean()
    else:
        loss = loss_map[eff].mean()

    if not torch.isfinite(loss):
        raise LossConfigError("focal_loss produced non-finite loss.")
    return loss


def tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    alpha: float = 0.3,
    beta: float = 0.7,
    smooth: float = 1e-12,
    present_only: bool = True,
    all_invalid: str = "error",
) -> torch.Tensor:
    """Multiclass Tversky loss over effective valid pixels.

    The Tversky index is a generalization of Dice and IoU:

        TP = sum(p * y)          # true positives
        FP = sum(p * (1 - y))    # false positives
        FN = sum((1 - p) * y)    # false negatives

        Tversky = TP / (TP + alpha * FP + beta * FN + smooth)

    Loss = 1 - Tversky.

    For multi-class segmentation with ``valid_mask`` and ``ignore_index``:

    1. ``eff = valid_mask & (target != ignore_index)`` selects effective pixels.
    2. Build per-class one-hot targets masked by ``eff``.
    3. Compute ``probs = softmax(logits, dim=1)``.
    4. For each class c:
         - TP_c = sum(probs[:,c] * target_onehot_c) over effective pixels
         - FP_c = sum(probs[:,c] * (1 - target_onehot_c)) over effective pixels
         - FN_c = sum((1 - probs[:,c]) * target_onehot_c) over effective pixels
         - Tversky_c = TP_c / (TP_c + alpha * FP_c + beta * FN_c + smooth)
    5. Loss = 1 - mean(Tversky_c over selected classes).

    Args:
        logits: raw segmentation logits ``[B, num_classes, H, W]``.
        target: integer target mask ``[B, H, W]`` with values ``0..num_classes-1``
            or ``ignore_index``.
        valid_mask: boolean mask ``[B, H, W]`` marking trustworthy pixels.
        num_classes: number of trainable classes.
        ignore_index: label value ignored by the loss (default 255).
        alpha: FP coefficient in Tversky denominator. Default 0.3.
        beta: FN coefficient in Tversky denominator. Default 0.7.
        smooth: added to numerator/denominator for numerical stability.
        present_only: if True, average Tversky only over classes with positive
            GT support in the effective pixel set.

    Returns:
        scalar tensor (mean Tversky loss over selected classes/pixels).

    Raises:
        LossConfigError: if inputs are invalid or no effective pixels exist
            and ``all_invalid`` is ``'error'``.
    """
    vm = _validate_inputs(
        logits, target, valid_mask, num_classes=num_classes, ignore_index=ignore_index
    )
    target_i64 = target.to(torch.int64)
    eff = vm & (target_i64 != int(ignore_index))
    if int(eff.sum().item()) == 0:
        return _handle_no_valid(logits, policy=all_invalid, name="tversky_loss")
    if not isinstance(alpha, (int, float)) or float(alpha) < 0.0 or not torch.isfinite(torch.tensor(float(alpha))):
        raise LossConfigError(f"alpha must be finite and >= 0; got {alpha!r}.")
    if not isinstance(beta, (int, float)) or float(beta) < 0.0 or not torch.isfinite(torch.tensor(float(beta))):
        raise LossConfigError(f"beta must be finite and >= 0; got {beta!r}.")
    if not isinstance(smooth, (int, float)) or float(smooth) <= 0.0:
        raise LossConfigError(f"smooth must be > 0; got {smooth!r}.")

    probs = torch.softmax(logits, dim=1)
    safe_target = target_i64.clone()
    safe_target[~eff] = 0
    one_hot = F.one_hot(safe_target, num_classes=num_classes).permute(0, 3, 1, 2).to(probs.dtype)
    one_hot = one_hot * eff.unsqueeze(1).to(probs.dtype)

    effective = eff.unsqueeze(1).to(probs.dtype)
    tp = (probs * one_hot).sum(dim=(0, 2, 3))
    fp = (probs * effective * (1.0 - one_hot)).sum(dim=(0, 2, 3))
    fn = ((1.0 - probs) * one_hot).sum(dim=(0, 2, 3))
    gt_support = one_hot.sum(dim=(0, 2, 3))

    denom = tp + float(alpha) * fp + float(beta) * fn + float(smooth)
    tversky = tp / denom.clamp_min(float(smooth))
    loss = 1.0 - tversky

    if present_only:
        present = gt_support > 0
        if not bool(present.any()):
            return _handle_no_valid(logits, policy=all_invalid, name="tversky_loss")
        loss = loss[present].mean()
    else:
        loss = loss.mean()

    if not torch.isfinite(loss):
        raise LossConfigError("tversky_loss produced non-finite loss.")
    return loss


def combined_segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    config: SegmentationLossConfig | None = None,
) -> LossResult:
    """Segmentation loss module supporting multiple loss types.

    Supported loss_type values in SegmentationLossConfig:
      - "ce_dice": weighted CE + weighted Dice (default, existing behaviour)
      - "focal_dice": multiclass focal loss + weighted Dice
      - "tversky_ce": multiclass Tversky loss + weighted CE
      - "combined": 0.5*CE + 0.5*Dice + 1.0*Focal with per-component weight control

    Class weights (cfg.class_weights) are applied exactly once:
      - In the CE/Tversky component if ce_weight > 0.
      - In the Dice component via its own class_weights parameter if dice_weight > 0.
      - In the Focal component if alpha is configured (focal_alpha).
      Documented policy avoids accidental double weighting.

    Args:
        logits: raw segmentation logits ``[B, num_classes, H, W]``.
        target: integer target mask ``[B, H, W]`` with values ``0..num_classes-1``
            or ``ignore_index``.
        valid_mask: boolean mask ``[B, H, W]`` marking trustworthy pixels.
        config: SegmentationLossConfig controlling loss type and coefficients.

    Returns:
        LossResult with total loss, named components, and effective_pixels count.

    Raises:
        LossConfigError: if inputs are invalid or loss type is unsupported.
    """
    cfg = config or SegmentationLossConfig()
    vm = _validate_inputs(
        logits, target, valid_mask, num_classes=cfg.num_classes, ignore_index=cfg.ignore_index
    )
    eff_pixels = int((vm & (target.to(torch.int64) != int(cfg.ignore_index))).sum().item())
    components: dict[str, torch.Tensor] = {}
    total = logits.sum() * 0.0

    loss_type = cfg.loss_type

    if loss_type == "ce_dice":
        # Original CE + Dice behaviour
        if float(cfg.ce_weight) > 0.0:
            ce = ignore_aware_cross_entropy(
                logits,
                target,
                valid_mask,
                num_classes=cfg.num_classes,
                ignore_index=cfg.ignore_index,
                class_weights=cfg.class_weights,
                all_invalid=cfg.all_invalid_loss,
            )
            components["ce"] = ce
            total = total + float(cfg.ce_weight) * ce
        if float(cfg.dice_weight) > 0.0:
            dl = dice_loss(
                logits,
                target,
                valid_mask,
                num_classes=cfg.num_classes,
                ignore_index=cfg.ignore_index,
                smooth=cfg.dice_smooth,
                class_weights=cfg.class_weights,
                present_only=cfg.dice_present_only,
                all_invalid=cfg.all_invalid_loss,
            )
            components["dice"] = dl
            total = total + float(cfg.dice_weight) * dl
    elif loss_type == "focal_dice":
        # Focal loss + Dice
        # focal_alpha is passed via config; if None, alpha=1 (no per-class scaling)
        focal = focal_loss(
            logits,
            target,
            valid_mask,
            num_classes=cfg.num_classes,
            ignore_index=cfg.ignore_index,
            gamma=cfg.focal_gamma,
            alpha=cfg.focal_alpha,
            smooth=1e-12,
            present_only=cfg.focal_present_only,
            all_invalid=cfg.all_invalid_loss,
        )
        components["focal"] = focal
        # focal coefficient fixed at 1.0 (applied once, no double weighting)
        total = total + 1.0 * focal
        if float(cfg.dice_weight) > 0.0:
            dl = dice_loss(
                logits,
                target,
                valid_mask,
                num_classes=cfg.num_classes,
                ignore_index=cfg.ignore_index,
                smooth=cfg.dice_smooth,
                class_weights=cfg.class_weights,
                present_only=cfg.dice_present_only,
                all_invalid=cfg.all_invalid_loss,
            )
            components["dice"] = dl
            total = total + float(cfg.dice_weight) * dl
    elif loss_type == "tversky_ce":
        # Tversky + CE: Tversky replaces Dice as the complement to CE.
        # We do not add Dice when using tversky_ce to avoid redundancy,
        # since Tversky generalizes Dice (alpha=beta=0.5 gives Dice).
        if float(cfg.ce_weight) > 0.0:
            ce = ignore_aware_cross_entropy(
                logits,
                target,
                valid_mask,
                num_classes=cfg.num_classes,
                ignore_index=cfg.ignore_index,
                class_weights=cfg.class_weights,
                all_invalid=cfg.all_invalid_loss,
            )
            components["ce"] = ce
            total = total + float(cfg.ce_weight) * ce
        # Add Tversky loss component (coefficient 1.0)
        tv = tversky_loss(
            logits,
            target,
            valid_mask,
            num_classes=cfg.num_classes,
            ignore_index=cfg.ignore_index,
            alpha=cfg.tversky_alpha,
            beta=cfg.tversky_beta,
            smooth=1e-12,
            present_only=cfg.tversky_present_only,
            all_invalid=cfg.all_invalid_loss,
        )
        components["tversky"] = tv
        total = total + 1.0 * tv
    elif loss_type == "combined":
        # Combined: 0.5*CE + 0.5*Dice + 1.0*Focal
        # Apply class weights exactly once per component
        # CE gets class_weights; Dice gets class_weights (present_only handles); Focal gets focal_alpha
        # No double weighting
        if float(cfg.ce_weight) > 0.0:
            ce = ignore_aware_cross_entropy(
                logits,
                target,
                valid_mask,
                num_classes=cfg.num_classes,
                ignore_index=cfg.ignore_index,
                class_weights=cfg.class_weights,
                all_invalid=cfg.all_invalid_loss,
            )
            components["ce"] = ce
            total = total + 0.5 * float(cfg.ce_weight) * ce
        if float(cfg.dice_weight) > 0.0:
            dl = dice_loss(
                logits,
                target,
                valid_mask,
                num_classes=cfg.num_classes,
                ignore_index=cfg.ignore_index,
                smooth=cfg.dice_smooth,
                class_weights=cfg.class_weights,
                present_only=cfg.dice_present_only,
                all_invalid=cfg.all_invalid_loss,
            )
            components["dice"] = dl
            total = total + 0.5 * float(cfg.dice_weight) * dl
        # Focal with config focal_alpha, fixed coefficient 1.0
        focal = focal_loss(
            logits,
            target,
            valid_mask,
            num_classes=cfg.num_classes,
            ignore_index=cfg.ignore_index,
            gamma=cfg.focal_gamma,
            alpha=cfg.focal_alpha,
            smooth=1e-12,
            present_only=cfg.focal_present_only,
            all_invalid=cfg.all_invalid_loss,
        )
        components["focal"] = focal
        total = total + 1.0 * focal  # fixed 1.0 coefficient
    else:
        raise LossConfigError(f"Unsupported loss_type '{loss_type}'. Supported: ce_dice, focal_dice, tversky_ce, combined")

    if not torch.isfinite(total):
        raise LossConfigError("combined loss produced non-finite total.")
    return LossResult(total=total, components=components, effective_pixels=eff_pixels)


class _SegmentationLossModule(torch.nn.Module):
    """nn.Module wrapper for DataLoader/training code."""

    def __init__(self, config: SegmentationLossConfig | None = None):
        super().__init__()
        self.config = config or SegmentationLossConfig()

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> LossResult:
        return combined_segmentation_loss(logits, target, valid_mask, config=self.config)


def build_loss(config: Mapping[str, Any] | SegmentationLossConfig | None = None) -> _SegmentationLossModule:
    """Build a configured loss module from a mapping or config object."""
    if config is None:
        cfg = SegmentationLossConfig()
    elif isinstance(config, SegmentationLossConfig):
        cfg = config
    elif isinstance(config, Mapping):
        class_weights = config.get("class_weights")
        if class_weights is not None:
            class_weights = tuple(float(x) for x in class_weights)
        loss_type = str(config.get("loss_type", "ce_dice")).lower()
        focal_gamma = float(config.get("focal_gamma", 2.0))
        focal_alpha = config.get("focal_alpha", None)
        if isinstance(focal_alpha, (list, tuple)):
            focal_alpha = tuple(float(x) for x in focal_alpha)
        elif focal_alpha is not None:
            focal_alpha = float(focal_alpha)
        focal_present_only = bool(config.get("focal_present_only", True))
        tversky_alpha = float(config.get("tversky_alpha", 0.3))
        tversky_beta = float(config.get("tversky_beta", 0.7))
        tversky_present_only = bool(config.get("tversky_present_only", True))
        ce_weight = float(config.get("ce_weight", 1.0))
        dice_weight = float(config.get("dice_weight", 1.0))
        dice_smooth = float(config.get("dice_smooth", 1e-6))
        dice_present_only = bool(config.get("dice_present_only", config.get("present_only", True)))
        all_invalid_loss = str(config.get("all_invalid_loss", "error"))

        if loss_type == "focal_dice":
            cfg = SegmentationLossConfig(
                num_classes=int(config.get("num_classes", NUM_CLASSES)),
                ignore_index=int(config.get("ignore_index", IGNORE_INDEX)),
                ce_weight=ce_weight,
                dice_weight=dice_weight,
                dice_smooth=dice_smooth,
                class_weights=class_weights,
                dice_present_only=dice_present_only,
                all_invalid_loss=all_invalid_loss,
                loss_type=loss_type,
                focal_gamma=focal_gamma,
                focal_alpha=focal_alpha,
                focal_present_only=focal_present_only,
            )
        elif loss_type == "tversky_ce":
            cfg = SegmentationLossConfig(
                num_classes=int(config.get("num_classes", NUM_CLASSES)),
                ignore_index=int(config.get("ignore_index", IGNORE_INDEX)),
                ce_weight=ce_weight,
                dice_weight=dice_weight,
                dice_smooth=dice_smooth,
                class_weights=class_weights,
                dice_present_only=dice_present_only,
                all_invalid_loss=all_invalid_loss,
                loss_type=loss_type,
                tversky_alpha=tversky_alpha,
                tversky_beta=tversky_beta,
                tversky_present_only=tversky_present_only,
            )
        elif loss_type == "combined":
            cfg = SegmentationLossConfig(
                num_classes=int(config.get("num_classes", NUM_CLASSES)),
                ignore_index=int(config.get("ignore_index", IGNORE_INDEX)),
                ce_weight=ce_weight,
                dice_weight=dice_weight,
                dice_smooth=dice_smooth,
                class_weights=class_weights,
                dice_present_only=dice_present_only,
                all_invalid_loss=all_invalid_loss,
                loss_type=loss_type,
                focal_gamma=focal_gamma,
                focal_alpha=focal_alpha,
                focal_present_only=focal_present_only,
                tversky_alpha=tversky_alpha,
                tversky_beta=tversky_beta,
                tversky_present_only=tversky_present_only,
            )
        else:
            # ce_dice default
            cfg = SegmentationLossConfig(
                num_classes=int(config.get("num_classes", NUM_CLASSES)),
                ignore_index=int(config.get("ignore_index", IGNORE_INDEX)),
                ce_weight=ce_weight,
                dice_weight=dice_weight,
                dice_smooth=dice_smooth,
                class_weights=class_weights,
                dice_present_only=dice_present_only,
                all_invalid_loss=all_invalid_loss,
            )
    else:
        raise LossConfigError("config must be a mapping, SegmentationLossConfig, or None.")
    return _SegmentationLossModule(cfg)


def compute_class_weights_from_counts(
    counts: Mapping[int, int] | Sequence[int],
    *,
    num_classes: int = NUM_CLASSES,
    mode: str = "inverse_frequency",
    clip_min: float = 0.25,
    clip_max: float = 4.0,
    eps: float = 1e-12,
) -> tuple[float, ...]:
    """Derive class weights from *training-only* pixel/sample counts.

    The caller is responsible for passing counts computed from the training
    split only.  This function never reads splits or datasets.

    ``inverse_frequency`` uses ``median(nonzero_count) / count_c`` and then
    clips to ``[clip_min, clip_max]``.  Classes with zero count receive
    ``clip_max`` (an explicit, documented fallback) so training can still run
    if a class is absent from a sampled training subset; such cases should be
    reported upstream.
    """
    if mode != "inverse_frequency":
        raise LossConfigError(f"Unsupported class weight mode {mode!r}.")
    if isinstance(counts, Mapping):
        values = [int(counts.get(i, 0)) for i in range(num_classes)]
    else:
        values = [int(x) for x in counts]
        if len(values) != num_classes:
            raise LossConfigError(
                f"counts length {len(values)} != num_classes {num_classes}."
            )
    if any(c < 0 for c in values):
        raise LossConfigError("counts must be non-negative.")
    nonzero = [c for c in values if c > 0]
    if not nonzero:
        raise LossConfigError("All class counts are zero; cannot derive weights.")
    median = float(torch.median(torch.tensor(nonzero, dtype=torch.float32)).item())
    weights: list[float] = []
    for c in values:
        if c <= 0:
            w = float(clip_max)
        else:
            w = median / max(float(c), eps)
        w = min(float(clip_max), max(float(clip_min), w))
        weights.append(float(w))
    return tuple(weights)
