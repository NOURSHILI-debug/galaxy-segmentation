"""Reproducibility utilities for D7.

Determinism is best-effort: identical seeds and config reduce variance, but
bitwise-identical results are not guaranteed across hardware, CUDA/cuDNN
versions, or PyTorch releases.  Deterministic GPU algorithms can also reduce
performance.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ReproducibilityConfig:
    seed: int = 42
    deterministic: bool = False
    benchmark: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer; got {self.seed!r}.")
        if not isinstance(self.deterministic, bool):
            raise ValueError("deterministic must be bool.")
        if not isinstance(self.benchmark, bool):
            raise ValueError("benchmark must be bool.")


def seed_everything(config: ReproducibilityConfig | int | dict[str, Any] = 42) -> dict[str, Any]:
    """Seed Python, NumPy, and PyTorch; configure deterministic flags."""
    if isinstance(config, int):
        cfg = ReproducibilityConfig(seed=config)
    elif isinstance(config, dict):
        cfg = ReproducibilityConfig(
            seed=int(config.get("seed", 42)),
            deterministic=bool(config.get("deterministic", False)),
            benchmark=bool(config.get("benchmark", False)),
        )
    else:
        cfg = config

    random.seed(cfg.seed)
    np.random.seed(cfg.seed % (2**32))
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    os.environ["PYTHONHASHSEED"] = str(cfg.seed)

    if cfg.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        # Do not force-disable global deterministic mode; caller may have set it.
        torch.backends.cudnn.benchmark = bool(cfg.benchmark)
        torch.backends.cudnn.deterministic = False

    return {
        "seed": cfg.seed,
        "deterministic": cfg.deterministic,
        "benchmark": torch.backends.cudnn.benchmark,
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
    }


def seed_worker(worker_id: int) -> None:
    """Deterministic worker seeding for DataLoader workers."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
