"""Training infrastructure (D7).

This package provides reproducibility, checkpointing, and a training/validation
engine for SegFormer-B0.  It does not launch real training runs by itself.
"""

from .checkpoint import load_checkpoint, save_checkpoint
from .engine import (
    TrainingEngine,
    build_model_from_config,
    build_optimizer,
    build_scheduler,
    compute_training_class_weights,
    validate_training_config,
)
from .reproducibility import seed_everything, seed_worker

__all__ = [
    "TrainingEngine",
    "build_model_from_config",
    "build_optimizer",
    "build_scheduler",
    "compute_training_class_weights",
    "load_checkpoint",
    "save_checkpoint",
    "seed_everything",
    "seed_worker",
    "validate_training_config",
]
