"""D6 ignore-aware segmentation metrics.

Metrics are accumulated from raw logits ``[B,C,H,W]`` or predictions and
integer targets ``[B,H,W]``.  The effective pixel set is::

    effective_valid = valid_mask & (target != ignore_index)

Only effective valid pixels contribute to the confusion matrix.  Aggregation
is count-based: batch confusion matrices are summed before metric
computation, so final metrics are not naive averages of batch metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from src.data.mask_decoder import IGNORE_INDEX, NUM_CLASSES, TRAINING_ID_TO_CLASS_NAME

__all__ = [
    "MetricConfigError",
    "SegmentationMetricConfig",
    "SegmentationMetrics",
    "compute_confusion_matrix",
]


class MetricConfigError(ValueError):
    """Raised for invalid metric configuration or inputs."""


@dataclass(frozen=True)
class SegmentationMetricConfig:
    """Serializable configuration for D6 metrics."""

    num_classes: int = NUM_CLASSES
    ignore_index: int = IGNORE_INDEX
    absent_class_policy: str = "exclude"  # "exclude" | "zero"
    class_names: tuple[str, ...] = tuple(
        TRAINING_ID_TO_CLASS_NAME[i] for i in range(NUM_CLASSES)
    )

    def __post_init__(self) -> None:
        if isinstance(self.num_classes, bool) or int(self.num_classes) < 1:
            raise MetricConfigError(f"num_classes must be >= 1; got {self.num_classes!r}.")
        if isinstance(self.ignore_index, bool) or int(self.ignore_index) < 0:
            raise MetricConfigError(f"ignore_index must be >= 0; got {self.ignore_index!r}.")
        if int(self.ignore_index) < int(self.num_classes):
            raise MetricConfigError("ignore_index must be outside trainable class range.")
        if self.absent_class_policy not in {"exclude", "zero"}:
            raise MetricConfigError(
                "absent_class_policy must be 'exclude' or 'zero'; "
                f"got {self.absent_class_policy!r}."
            )
        if len(self.class_names) != int(self.num_classes):
            raise MetricConfigError(
                f"class_names length {len(self.class_names)} != num_classes {self.num_classes}."
            )


def _validate_inputs(
    preds_or_logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    *,
    num_classes: int,
    ignore_index: int,
    from_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(target, torch.Tensor) or target.ndim != 3:
        raise MetricConfigError("target must be [B,H,W].")
    target_i64 = target.to(torch.int64)
    if valid_mask is None:
        vm = torch.ones_like(target_i64, dtype=torch.bool)
    else:
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
            raise MetricConfigError("valid_mask must be bool [B,H,W].")
        if tuple(valid_mask.shape) != tuple(target.shape):
            raise MetricConfigError("valid_mask shape must match target.")
        vm = valid_mask

    allowed = (target_i64 == int(ignore_index)) | (
        (target_i64 >= 0) & (target_i64 < int(num_classes))
    )
    if not bool(allowed.all()):
        bad = torch.unique(target_i64[~allowed]).detach().cpu().tolist()
        raise MetricConfigError(f"target contains unsupported values {bad}.")

    if from_logits:
        if not isinstance(preds_or_logits, torch.Tensor) or preds_or_logits.ndim != 4:
            raise MetricConfigError("logits must be [B,C,H,W].")
        if preds_or_logits.shape[0] != target.shape[0] or preds_or_logits.shape[2:] != target.shape[1:]:
            raise MetricConfigError("logits spatial/batch shape must match target.")
        if preds_or_logits.shape[1] != int(num_classes):
            raise MetricConfigError("logits channels must equal num_classes.")
        if not torch.is_floating_point(preds_or_logits):
            raise MetricConfigError("logits must be floating point.")
        if not torch.isfinite(preds_or_logits).all():
            raise MetricConfigError("logits contain non-finite values.")
        preds = preds_or_logits.argmax(dim=1).to(torch.int64)
    else:
        if not isinstance(preds_or_logits, torch.Tensor) or preds_or_logits.ndim != 3:
            raise MetricConfigError("predictions must be [B,H,W].")
        if tuple(preds_or_logits.shape) != tuple(target.shape):
            raise MetricConfigError("prediction shape must match target.")
        preds = preds_or_logits.to(torch.int64)
        pred_ok = (preds >= 0) & (preds < int(num_classes))
        if not bool(pred_ok.all()):
            bad = torch.unique(preds[~pred_ok]).detach().cpu().tolist()
            raise MetricConfigError(f"predictions contain unsupported values {bad}.")

    eff = vm & (target_i64 != int(ignore_index))
    return preds, target_i64, eff


def compute_confusion_matrix(
    preds_or_logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    from_logits: bool = False,
) -> torch.Tensor:
    """Return a ``[C,C]`` int64 confusion matrix over effective valid pixels.

    Rows are ground truth, columns are predictions.
    """
    preds, target_i64, eff = _validate_inputs(
        preds_or_logits,
        target,
        valid_mask,
        num_classes=num_classes,
        ignore_index=ignore_index,
        from_logits=from_logits,
    )
    if not bool(eff.any()):
        return torch.zeros((num_classes, num_classes), dtype=torch.int64)
    t = target_i64[eff]
    p = preds[eff]
    idx = t * int(num_classes) + p
    cm = torch.bincount(idx, minlength=int(num_classes) * int(num_classes))
    return cm.reshape(int(num_classes), int(num_classes)).to(torch.int64)


def _safe_div(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(numerator, dtype=torch.float64)
    valid = denominator > 0
    out[valid] = numerator[valid].to(torch.float64) / denominator[valid].to(torch.float64)
    return out


class SegmentationMetrics:
    """Count-based segmentation metric accumulator."""

    def __init__(self, config: SegmentationMetricConfig | Mapping[str, Any] | None = None):
        if config is None:
            cfg = SegmentationMetricConfig()
        elif isinstance(config, SegmentationMetricConfig):
            cfg = config
        elif isinstance(config, Mapping):
            cfg = SegmentationMetricConfig(
                num_classes=int(config.get("num_classes", NUM_CLASSES)),
                ignore_index=int(config.get("ignore_index", IGNORE_INDEX)),
                absent_class_policy=str(config.get("absent_class_policy", "exclude")),
                class_names=tuple(
                    config.get(
                        "class_names",
                        tuple(TRAINING_ID_TO_CLASS_NAME[i] for i in range(int(config.get("num_classes", NUM_CLASSES)))),
                    )
                ),
            )
        else:
            raise MetricConfigError("config must be SegmentationMetricConfig, mapping, or None.")
        self.config = cfg
        self.reset()

    def reset(self) -> None:
        c = int(self.config.num_classes)
        self.confusion_matrix = torch.zeros((c, c), dtype=torch.int64)
        self.effective_pixels = 0
        self.batches = 0

    @property
    def num_classes(self) -> int:
        return int(self.config.num_classes)

    def update(
        self,
        preds_or_logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        from_logits: bool = False,
    ) -> torch.Tensor:
        cm = compute_confusion_matrix(
            preds_or_logits,
            target,
            valid_mask,
            num_classes=self.config.num_classes,
            ignore_index=self.config.ignore_index,
            from_logits=from_logits,
        )
        self.confusion_matrix = self.confusion_matrix + cm.cpu()
        self.effective_pixels += int(cm.sum().item())
        self.batches += 1
        return cm

    def compute(self) -> dict[str, Any]:
        cm = self.confusion_matrix.to(torch.float64)
        tp = torch.diag(cm)
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp
        support = cm.sum(dim=1)
        pred_support = cm.sum(dim=0)
        union = support + pred_support - tp

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1_denom = precision + recall
        f1 = torch.zeros_like(precision)
        valid_f1 = f1_denom > 0
        f1[valid_f1] = 2 * precision[valid_f1] * recall[valid_f1] / f1_denom[valid_f1]
        iou = _safe_div(tp, union)
        dice = _safe_div(2 * tp, 2 * tp + fp + fn)

        present = support > 0
        if self.config.absent_class_policy == "exclude":
            macro_mask = present
        else:
            macro_mask = torch.ones_like(present, dtype=torch.bool)

        def macro(values: torch.Tensor) -> float | None:
            selected = values[macro_mask]
            if selected.numel() == 0:
                return None
            return float(selected.mean().item())

        total = cm.sum()
        pixel_accuracy = float((tp.sum() / total).item()) if float(total.item()) > 0 else None

        per_class: dict[str, Any] = {}
        for i, name in enumerate(self.config.class_names):
            per_class[name] = {
                "index": i,
                "support": int(support[i].item()),
                "predicted_support": int(pred_support[i].item()),
                "tp": int(tp[i].item()),
                "fp": int(fp[i].item()),
                "fn": int(fn[i].item()),
                "tn": int((total - tp[i] - fp[i] - fn[i]).item()),
                "precision": float(precision[i].item()) if bool(macro_mask[i].item() or pred_support[i].item() > 0 or support[i].item() > 0) else 0.0,
                "recall": float(recall[i].item()) if bool(support[i].item() > 0) else (0.0 if self.config.absent_class_policy == "zero" else None),
                "f1": float(f1[i].item()) if bool((support[i].item() > 0) or (self.config.absent_class_policy == "zero")) else None,
                "iou": float(iou[i].item()) if bool((support[i].item() > 0) or (self.config.absent_class_policy == "zero")) else None,
                "dice": float(dice[i].item()) if bool((support[i].item() > 0) or (self.config.absent_class_policy == "zero")) else None,
                "present_in_ground_truth": bool(present[i].item()),
            }

        # For exclude policy, absent GT class with FP has undefined recall/IoU/Dice/F1
        # and is excluded from macro; precision may be 0.0 if predicted but we keep
        # it visible as class-level detail.
        if self.config.absent_class_policy == "exclude":
            for i, name in enumerate(self.config.class_names):
                if not bool(present[i].item()):
                    per_class[name]["recall"] = None
                    per_class[name]["f1"] = None
                    per_class[name]["iou"] = None
                    per_class[name]["dice"] = None
                    per_class[name]["precision"] = float(precision[i].item()) if float(pred_support[i].item()) > 0 else None

        return {
            "config": {
                "num_classes": self.config.num_classes,
                "ignore_index": self.config.ignore_index,
                "absent_class_policy": self.config.absent_class_policy,
                "class_names": list(self.config.class_names),
                "aggregation": "count_based_confusion_matrix",
            },
            "effective_pixels": self.effective_pixels,
            "batches": self.batches,
            "pixel_accuracy": pixel_accuracy,
            "macro_precision": macro(precision),
            "macro_recall": macro(recall),
            "macro_f1": macro(f1),
            "macro_iou": macro(iou),
            "macro_dice": macro(dice),
            "per_class": per_class,
            "confusion_matrix": self.confusion_matrix.tolist(),
        }
