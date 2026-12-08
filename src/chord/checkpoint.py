"""Strict loading for native CHORD checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from .model import CHORD


CHECKPOINT_FORMAT_VERSION = 1


def load_checkpoint(
    model: CHORD,
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a versioned CHORD checkpoint with an exact state-dict match."""

    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("A CHORD checkpoint must be a mapping")
    version = checkpoint.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported CHORD checkpoint format {version!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION}"
        )
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("CHORD checkpoint is missing model_state_dict")
    model.load_state_dict(state, strict=True)
    return dict(checkpoint)
