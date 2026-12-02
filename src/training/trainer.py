"""Compatibility wrapper for D7 training engine."""

from .engine import EarlyStoppingState, TrainingConfigError, TrainingEngine, build_optimizer, build_scheduler, validate_training_config

__all__ = [
    "EarlyStoppingState",
    "TrainingConfigError",
    "TrainingEngine",
    "build_optimizer",
    "build_scheduler",
    "validate_training_config",
]
