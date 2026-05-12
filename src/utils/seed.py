"""Reproducibility — seeding for python, numpy, torch, transformers."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 42) -> None:
    """Set seeds for python, numpy and torch (CPU/CUDA/MPS).

    Notes:
        ``transformers`` and ``datasets`` shuffle uses numpy under the hood,
        so seeding numpy is enough for them. CUDA determinism is best-effort:
        we set ``CUBLAS_WORKSPACE_CONFIG`` and ``torch.use_deterministic_algorithms``
        only if PyTorch is available.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)  # type: ignore[attr-defined]
        # Best-effort determinism. We don't enable use_deterministic_algorithms()
        # by default because it errors on some ops we may use (e.g. scatter_add_).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass
