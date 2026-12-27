"""Device selection utilities for Apple Silicon (MPS), CUDA, and CPU."""

from __future__ import annotations

import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Return the best available PyTorch device (or a requested override)."""
    if preferred is not None and preferred.lower() != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
