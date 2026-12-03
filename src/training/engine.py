"""D7 training/validation engine for SegFormer-B0 segmentation.

The engine integrates D5 datasets/dataloaders, D6 losses/metrics, and D7
checkpoint/reproducibility utilities.  It is designed for testability; callers
inject model/dataloaders/loss/metrics.  No real training is launched by import.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import SegmentationMetrics
from src.models.input_adapter import build_input_adapter
from src.models.segformer import SegFormerForSegmentation
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.losses import (
    SegmentationLossConfig,
    build_loss,
    compute_class_weights_from_counts,
)
from src.training.reproducibility import seed_everything


class TrainingConfigError(ValueError):
    """Raised for invalid training configuration."""


@dataclass
class EarlyStoppingState:
    patience: int = 8
    min_delta: float = 0.0
    best: float = -float("inf")
    bad_epochs: int = 0

    def update(self, value: float) -> bool:
        improved = value > (self.best + self.min_delta)
        if improved:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise TrainingConfigError(msg)


def validate_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a training config dict."""
    cfg = json.loads(json.dumps(dict(config)))  # plain-data copy
    _require(isinstance(cfg.get("seed", 42), int) and cfg.get("seed", 42) >= 0, "seed must be >= 0 int")
    cfg["seed"] = int(cfg.get("seed", 42))
    cfg["epochs"] = int(cfg.get("epochs", 1))
    _require(cfg["epochs"] >= 1, "epochs must be >= 1")
    cfg["batch_size"] = int(cfg.get("batch_size", 2))
    cfg["eval_batch_size"] = int(cfg.get("eval_batch_size", cfg["batch_size"]))
    _require(cfg["batch_size"] >= 1, "batch_size must be >= 1")
    _require(cfg["eval_batch_size"] >= 1, "eval_batch_size must be >= 1")
    cfg["lr"] = float(cfg.get("lr", 6e-5))
    _require(math.isfinite(cfg["lr"]) and cfg["lr"] >= 0, "lr must be finite and >= 0")
    cfg["weight_decay"] = float(cfg.get("weight_decay", 0.01))
    _require(math.isfinite(cfg["weight_decay"]) and cfg["weight_decay"] >= 0, "weight_decay must be >= 0")
    cfg["grad_clip_norm"] = cfg.get("grad_clip_norm", 1.0)
    if cfg["grad_clip_norm"] is not None:
        cfg["grad_clip_norm"] = float(cfg["grad_clip_norm"])
        _require(cfg["grad_clip_norm"] > 0, "grad_clip_norm must be > 0 or null")
    cfg["amp"] = bool(cfg.get("amp", False))
    cfg["patience"] = int(cfg.get("patience", 8))
    _require(cfg["patience"] >= 1, "patience must be >= 1")
    cfg["min_delta"] = float(cfg.get("min_delta", 0.0))
    _require(cfg["min_delta"] >= 0, "min_delta must be >= 0")
    dev = str(cfg.get("device", "auto"))
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["device"] = dev
    cfg["checkpoint_dir"] = str(cfg.get("checkpoint_dir", "experiments/segformer/run_001/checkpoints"))
    cfg["log_interval"] = int(cfg.get("log_interval", 10))
    _require(cfg["log_interval"] >= 1, "log_interval must be >= 1")
    augmentation = cfg.get("augmentation", "no_aug")
    if isinstance(augmentation, dict):
        augmentation = augmentation.get("strategy", "no_aug")
    augmentation = str(augmentation).strip().lower()
    _require(
        augmentation in {"no_aug", "hflip", "vflip", "rotate90", "combined"},
        "augmentation must be one of no_aug, hflip, vflip, rotate90, combined",
    )
    cfg["augmentation"] = augmentation

    sampling = cfg.get("sampling", "uniform")
    if isinstance(sampling, dict):
        sampling_cfg = dict(sampling)
    else:
        sampling_cfg = {"strategy": sampling}
    sampling_strategy = str(sampling_cfg.get("strategy", "uniform")).strip().lower()
    _require(
        sampling_strategy in {"uniform", "bar_presence", "weighted"},
        "sampling strategy must be uniform, bar_presence, or weighted",
    )
    sampling_cfg["strategy"] = sampling_strategy
    sampling_cfg["strength"] = float(sampling_cfg.get("strength", 1.0))
    _require(
        math.isfinite(sampling_cfg["strength"]) and 0.0 <= sampling_cfg["strength"] <= 10.0,
        "sampling.strength must be finite and in [0,10]",
    )
    sampling_cfg["seed"] = int(sampling_cfg.get("seed", cfg["seed"]))
    _require(sampling_cfg["seed"] >= 0, "sampling.seed must be >= 0")
    per_class = sampling_cfg.get("per_class_weights")
    if per_class is not None:
        _require(
            isinstance(per_class, (list, tuple)) and len(per_class) == 4,
            "sampling.per_class_weights must contain exactly 4 values",
        )
        per_class = [float(value) for value in per_class]
        _require(
            all(math.isfinite(value) and value >= 0.0 for value in per_class),
            "sampling.per_class_weights must be finite and nonnegative",
        )
        sampling_cfg["per_class_weights"] = per_class
    cfg["sampling"] = sampling_cfg

    # Input strategy must be explicit; unresolved is allowed only as explicit unresolved.
    model_cfg = dict(cfg.get("model", {}))
    strategy = model_cfg.get("input_strategy")
    allowed = {"three_band_selected", "five_channel_adapter", "unresolved"}
    _require(strategy in allowed, f"model.input_strategy must be one of {sorted(allowed)}")
    if strategy == "three_band_selected":
        bands = model_cfg.get("band_indices")
        _require(isinstance(bands, list) and len(bands) == 3, "three_band_selected requires band_indices of length 3")
        _require(len(set(bands)) == 3, "band_indices must be unique")
    if strategy == "five_channel_adapter":
        # Engine does not invent adapter; require explicit acknowledgement.
        spec = model_cfg.get("adapter_spec")
        _require(isinstance(spec, dict) and bool(spec), "five_channel_adapter requires explicit adapter_spec dict")
        _require(str(spec.get("type", "")).strip() != "", "adapter_spec.type is required")
        _require(int(spec.get("in_channels", 5)) == 5, "five_channel_adapter requires adapter_spec.in_channels==5")
        _require(int(spec.get("out_channels", 3)) == 3, "five_channel_adapter requires adapter_spec.out_channels==3")
    cfg["model"] = model_cfg

    sch = dict(cfg.get("scheduler", {"name": "reduce_on_plateau"}))
    name = str(sch.get("name", "reduce_on_plateau")).lower()
    _require(name in {"none", "reduce_on_plateau"}, f"unsupported scheduler {name!r}")
    if name == "reduce_on_plateau":
        sch.setdefault("mode", "max")
        sch.setdefault("factor", 0.5)
        sch.setdefault("patience", 2)
        sch.setdefault("min_lr", 1e-7)
        _require(sch["mode"] in {"min", "max"}, "scheduler.mode must be min|max")
        _require(0 < float(sch["factor"]) < 1, "scheduler.factor must be in (0,1)")
        _require(int(sch["patience"]) >= 0, "scheduler.patience must be >= 0")
        _require(float(sch["min_lr"]) >= 0, "scheduler.min_lr must be >= 0")
    cfg["scheduler"] = sch
    return cfg


def build_optimizer(model: torch.nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    cfg = validate_training_config(config)
    opt = cfg.get("optimizer", "adamw")
    if isinstance(opt, dict):
        name = str(opt.get("name", "adamw")).lower()
    else:
        name = str(opt).lower()
    _require(name == "adamw", f"unsupported optimizer {name!r}")
    params = [p for p in model.parameters() if p.requires_grad]
    _require(len(params) > 0, "optimizer received no trainable parameters")
    return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def build_scheduler(optimizer: torch.optim.Optimizer, config: Mapping[str, Any]):
    cfg = validate_training_config(config)
    sch = cfg["scheduler"]
    if sch["name"] == "none":
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=sch["mode"],
        factor=float(sch["factor"]),
        patience=int(sch["patience"]),
        min_lr=float(sch["min_lr"]),
    )


def build_model_from_config(config: Mapping[str, Any]) -> SegFormerForSegmentation:
    """Build SegFormer-B0 according to explicit D8 input strategy.

    This function refuses unresolved input strategy to prevent accidental real
    training with ambiguous channel handling.
    """
    cfg = validate_training_config(config)
    model_cfg = cfg.get("model", {})
    strategy = model_cfg.get("input_strategy")
    _require(strategy != "unresolved", "Cannot build training model: model.input_strategy is unresolved.")
    num_classes = int(model_cfg.get("num_classes", 4))
    ignore_index = int(model_cfg.get("ignore_index", 255))
    encoder_checkpoint = str(model_cfg.get("encoder_checkpoint", "nvidia/mit-b0"))
    pretrained = bool(model_cfg.get("pretrained", True))
    if strategy == "three_band_selected":
        band_indices = model_cfg.get("band_indices")
        _require(isinstance(band_indices, list) and len(band_indices) == 3, "three_band_selected requires band_indices")
        model = SegFormerForSegmentation(
            encoder_checkpoint=encoder_checkpoint,
            in_channels=3,
            num_classes=num_classes,
            input_adapter=None,
            pretrained=pretrained,
            ignore_index=ignore_index,
        )
        return model
    if strategy == "five_channel_adapter":
        spec = model_cfg.get("adapter_spec")
        adapter = build_input_adapter(spec)
        model = SegFormerForSegmentation(
            encoder_checkpoint=encoder_checkpoint,
            in_channels=5,
            num_classes=num_classes,
            input_adapter=adapter,
            pretrained=pretrained,
            ignore_index=ignore_index,
        )
        return model
    raise TrainingConfigError(f"Unsupported model.input_strategy: {strategy!r}")


def _autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=enabled)
    if device.type == "cpu":
        # torch.autocast supports cpu in recent torch; enabled False is safe.
        return torch.autocast(device_type="cpu", enabled=enabled)
    return torch.autocast(device_type=device.type, enabled=enabled)


def _make_grad_scaler(device: torch.device, enabled: bool):
    try:
        return torch.amp.GradScaler(device=device.type, enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled and device.type == "cuda")


def compute_training_class_weights(
    train_loader: DataLoader,
    *,
    num_classes: int = 4,
    ignore_index: int = 255,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Compute class weights from training split only.

    Uses target labels and valid_mask; excludes ignore_index and invalid pixels.
    Never inspects val/test.
    """
    counts = torch.zeros(num_classes, dtype=torch.long)
    effective = 0
    for batch in train_loader:
        target = batch["mask"]
        if not isinstance(target, torch.Tensor):
            target = torch.as_tensor(target)
        target = target.to(device)
        valid = batch.get("valid_mask")
        if valid is not None:
            valid = valid.to(device=device, dtype=torch.bool)
            eff = valid & (target != ignore_index)
        else:
            eff = target != ignore_index
        t = target[eff]
        if t.numel() == 0:
            continue
        t = t.to(torch.long)
        counts += torch.bincount(t, minlength=num_classes).cpu()
        effective += int(t.numel())
    weights = compute_class_weights_from_counts(counts.tolist(), num_classes=num_classes)
    return {
        "counts": counts.tolist(),
        "effective_pixels": effective,
        "weights": list(weights),
        "num_classes": num_classes,
        "ignore_index": ignore_index,
        "source": "training_split_only",
    }


class TrainingEngine:
    """Reusable training/validation engine."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        config: Mapping[str, Any],
        train_loader: DataLoader | None = None,
        val_loader: DataLoader | None = None,
        loss_fn=None,
        metric_config: Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.config = validate_training_config(config)
        self.device = torch.device(device or self.config["device"])
        self.model = model.to(self.device)
        self._validate_model_strategy()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn or build_loss(self.config.get("loss", {}))
        self.loss_fn = self.loss_fn.to(self.device) if hasattr(self.loss_fn, "to") else self.loss_fn
        self.metric_config = dict(metric_config or self.config.get("metrics", {}))
        self.optimizer = build_optimizer(self.model, self.config)
        self.scheduler = build_scheduler(self.optimizer, self.config)
        self.scaler = _make_grad_scaler(self.device, bool(self.config["amp"] and self.device.type == "cuda"))
        self.early_stopping = EarlyStoppingState(
            patience=int(self.config["patience"]), min_delta=float(self.config["min_delta"])
        )
        self.history: list[dict[str, Any]] = []
        self.best_val_macro_dice: float | None = None
        self.best_epoch: int | None = None

    @property
    def checkpoint_dir(self) -> Path:
        p = Path(self.config["checkpoint_dir"])
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _validate_model_strategy(self) -> None:
        strategy = self.config.get("model", {}).get("input_strategy")
        if strategy == "unresolved":
            raise TrainingConfigError("Cannot initialize TrainingEngine with unresolved model.input_strategy.")
        in_channels = getattr(self.model, "in_channels", None)
        adapter = getattr(self.model, "input_adapter", None)
        if strategy == "three_band_selected":
            if in_channels is not None and int(in_channels) != 3:
                raise TrainingConfigError(
                    f"three_band_selected requires model.in_channels==3, got {in_channels!r}."
                )
        if strategy == "five_channel_adapter":
            if in_channels is not None and int(in_channels) != 5:
                raise TrainingConfigError(
                    f"five_channel_adapter requires model.in_channels==5, got {in_channels!r}."
                )
            if adapter is None or isinstance(adapter, torch.nn.Identity):
                raise TrainingConfigError(
                    "five_channel_adapter requires an explicit non-Identity input_adapter."
                )

    def _batch_to_device(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(batch)
        for k in ("image", "mask", "valid_mask"):
            if k in out and isinstance(out[k], torch.Tensor):
                out[k] = out[k].to(self.device, non_blocking=False)
        return out

    def _forward_logits(self, images: torch.Tensor) -> torch.Tensor:
        out = self.model(images)
        if isinstance(out, dict):
            if "logits" in out:
                out = out["logits"]
            else:
                raise TrainingConfigError("Model dict output must contain 'logits'.")
        if not isinstance(out, torch.Tensor):
            raise TrainingConfigError(f"Model output must be Tensor; got {type(out).__name__}")
        return out

    def _check_finite(self, tensor: torch.Tensor, name: str, batch_meta: Mapping[str, Any]) -> None:
        if not torch.isfinite(tensor).all():
            ids = batch_meta.get("sample_id", batch_meta.get("sample_ids", "?"))
            raise RuntimeError(f"Non-finite {name} encountered for samples {ids!r}")

    def train_epoch(self, epoch: int) -> dict[str, Any]:
        _require(self.train_loader is not None, "train_loader is required")
        self.model.train()
        metrics = SegmentationMetrics(self.metric_config)
        total_loss = 0.0
        total_ce = 0.0
        total_dice = 0.0
        n = 0
        t0 = time.time()
        ordered_sample_ids: list[str] = []

        for step, batch in enumerate(self.train_loader):
            batch = self._batch_to_device(batch)
            images = batch["image"]
            target = batch["mask"]
            valid = batch.get("valid_mask")
            sample_ids = batch.get("sample_id", batch.get("sample_ids"))
            if isinstance(sample_ids, (list, tuple)):
                ordered_sample_ids.extend(str(sample_id) for sample_id in sample_ids)

            self.optimizer.zero_grad(set_to_none=True)
            with _autocast_context(self.device, bool(self.config["amp"] and self.device.type == "cuda")):
                logits = self._forward_logits(images)
                loss_result = self.loss_fn(logits, target, valid)
                loss = loss_result.total if hasattr(loss_result, "total") else loss_result
                components = getattr(loss_result, "components", {})
            self._check_finite(loss, "loss", batch)

            self.scaler.scale(loss).backward()
            if self.config["grad_clip_norm"] is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config["grad_clip_norm"]))
            for p in self.model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError(f"Non-finite gradient encountered for samples {sample_ids!r}")
            self.scaler.step(self.optimizer)
            self.scaler.update()

            metrics.update(logits.detach(), target.detach(), None if valid is None else valid.detach(), from_logits=True)
            bs = int(images.shape[0])
            total_loss += float(loss.detach().item()) * bs
            if "ce" in components:
                total_ce += float(components["ce"].detach().item()) * bs
            if "dice" in components:
                total_dice += float(components["dice"].detach().item()) * bs
            n += bs

        m = metrics.compute()
        dt = time.time() - t0
        return {
            "epoch": epoch,
            "split": "train",
            "loss": total_loss / max(n, 1),
            "ce_loss": total_ce / max(n, 1),
            "dice_loss": total_dice / max(n, 1),
            "metrics": m,
            "samples": n,
            "seconds": dt,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "ordered_sample_ids": ordered_sample_ids,
        }

    @torch.no_grad()
    def validate(self, epoch: int) -> dict[str, Any]:
        _require(self.val_loader is not None, "val_loader is required")
        self.model.eval()
        metrics = SegmentationMetrics(self.metric_config)
        total_loss = 0.0
        total_ce = 0.0
        total_dice = 0.0
        n = 0
        t0 = time.time()
        for batch in self.val_loader:
            batch = self._batch_to_device(batch)
            images = batch["image"]
            target = batch["mask"]
            valid = batch.get("valid_mask")
            with _autocast_context(self.device, bool(self.config["amp"] and self.device.type == "cuda")):
                logits = self._forward_logits(images)
                loss_result = self.loss_fn(logits, target, valid)
                loss = loss_result.total if hasattr(loss_result, "total") else loss_result
                components = getattr(loss_result, "components", {})
            self._check_finite(loss, "validation loss", batch)
            metrics.update(logits, target, valid, from_logits=True)
            bs = int(images.shape[0])
            total_loss += float(loss.item()) * bs
            if "ce" in components:
                total_ce += float(components["ce"].item()) * bs
            if "dice" in components:
                total_dice += float(components["dice"].item()) * bs
            n += bs
        m = metrics.compute()
        macro_dice = m.get("macro_dice")
        return {
            "epoch": epoch,
            "split": "val",
            "loss": total_loss / max(n, 1),
            "ce_loss": total_ce / max(n, 1),
            "dice_loss": total_dice / max(n, 1),
            "metrics": m,
            "macro_dice": macro_dice,
            "samples": n,
            "seconds": time.time() - t0,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }

    def save(self, path: str | Path, *, epoch: int, is_best: bool = False) -> Path:
        meta = {
            "is_best": is_best,
            "best_val_macro_dice": self.best_val_macro_dice,
            "best_epoch": self.best_epoch,
            "history_len": len(self.history),
            "split_references": self.config.get("data", {}).get("splits"),
            "input_strategy": self.config.get("model", {}).get("input_strategy"),
        }
        return save_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=epoch,
            best_val_macro_dice=self.best_val_macro_dice,
            config=self.config,
            metadata=meta,
        )

    def load(self, path: str | Path, *, strict: bool = True) -> dict[str, Any]:
        payload = load_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            map_location=self.device,
            strict=strict,
        )
        self.best_val_macro_dice = payload.get("best_val_macro_dice")
        return payload

    def fit(self) -> dict[str, Any]:
        _require(self.train_loader is not None and self.val_loader is not None, "train_loader and val_loader required")
        seed_everything(self.config.get("seed", 42))
        start_epoch = 1
        for epoch in range(start_epoch, int(self.config["epochs"]) + 1):
            train_stats = self.train_epoch(epoch)
            val_stats = self.validate(epoch)
            macro_dice = val_stats.get("macro_dice")
            _require(macro_dice is not None and math.isfinite(float(macro_dice)), "validation macro_dice undefined; cannot select checkpoint")
            macro_dice = float(macro_dice)
            improved = self.early_stopping.update(macro_dice)
            if self.best_val_macro_dice is None or macro_dice > self.best_val_macro_dice:
                self.best_val_macro_dice = macro_dice
                self.best_epoch = epoch
                self.save(self.checkpoint_dir / "best.pt", epoch=epoch, is_best=True)
            self.save(self.checkpoint_dir / "last.pt", epoch=epoch, is_best=False)
            if self.scheduler is not None:
                self.scheduler.step(macro_dice)
            row = {"epoch": epoch, "train": train_stats, "val": val_stats, "improved": improved, "best_val_macro_dice": self.best_val_macro_dice}
            self.history.append(row)
            with (self.checkpoint_dir / "history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            if self.early_stopping.should_stop:
                break
        summary = {
            "best_val_macro_dice": self.best_val_macro_dice,
            "best_epoch": self.best_epoch,
            "epochs_ran": len(self.history),
            "history": self.history,
            "sampling": getattr(self.train_loader, "sampling_metadata", {"strategy": "uniform", "training_only": True}),
        }
        (self.checkpoint_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
