"""Helpers for the small trainable slice of the model's state.

The frozen backbones hold ~150M parameters; only adapters, compressors, fusion and
classifier heads (~2-3M) are trained. Best-epoch snapshots and federated
aggregation only ever touch this slice.
"""

from __future__ import annotations

import torch
from torch import nn

# VQ codebook buffers change during training (EMA), so they are treated as trainable.
_DYNAMIC_BUFFER_TAGS = ("codebook", "embed_avg", "cluster_size")


def trainable_keys(model: nn.Module) -> set[str]:
    keep = {name for name, p in model.named_parameters() if p.requires_grad}
    keep |= {name for name, _ in model.named_buffers() if any(t in name for t in _DYNAMIC_BUFFER_TAGS)}
    return keep


def trainable_state(model: nn.Module, keys: set[str] | None = None) -> dict[str, torch.Tensor]:
    """CPU copy of the trainable parameters and dynamic buffers."""
    keys = trainable_keys(model) if keys is None else keys
    return {k: v.cpu().clone() for k, v in model.state_dict().items() if k in keys}


def load_partial_state(model: nn.Module, partial: dict[str, torch.Tensor]) -> None:
    """Load only the keys present in ``partial`` into ``model``."""
    full = model.state_dict()
    for k, v in partial.items():
        full[k] = v.to(full[k].device) if k in full else v
    model.load_state_dict(full, strict=False)
