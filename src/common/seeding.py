"""Seed every RNG the experiments touch."""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED = 0


def seed_python_numpy(seed: int) -> None:
    """Seed Python's `random` and NumPy's legacy global RNG."""
    os.environ["PYTHONHASHSEED"] = str(seed)  # affects subprocesses only
    random.seed(seed)
    np.random.seed(seed)


def numpy_rng(seed: int) -> np.random.Generator:
    """Explicit NumPy Generator; prefer passing this around over the global RNG."""
    return np.random.default_rng(seed)


def seed_torch(seed: int) -> None:
    """Seed torch (CPU + all CUDA devices) and request deterministic kernels.

    Raises ImportError if torch is not installed (no silent skip). Must be called
    before the first CUDA operation so CUBLAS_WORKSPACE_CONFIG takes effect.
    Ops without a deterministic implementation emit a warning rather than crash
    (warn_only=True); those warnings are visible in the notebook output.
    """
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch. Use this in notebooks."""
    seed_python_numpy(seed)
    seed_torch(seed)
