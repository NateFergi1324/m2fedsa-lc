"""Uplink bits per sample for each compressor, measured at the real cut-layer shapes."""

from __future__ import annotations

import torch
from torch import nn

from .models import (
    ContinuousCompressor,
    IdentityCompressor,
    RandomLinearProjection,
    UniformQuantizer,
    VQCompressor,
)
from .utils import to_device


def compressor_bits(c: nn.Module, n_tokens: int, dim: int) -> float:
    """Bits one sample sends over the uplink through compressor ``c``."""
    if isinstance(c, ContinuousCompressor):
        return n_tokens * c.k * 32
    if isinstance(c, VQCompressor):
        return n_tokens * c.bits_per_code
    if isinstance(c, UniformQuantizer):
        return n_tokens * dim * c.n_bits
    if isinstance(c, RandomLinearProjection):
        return n_tokens * c.k * 32
    if isinstance(c, IdentityCompressor):
        return n_tokens * dim * 32
    return n_tokens * dim * 32


@torch.no_grad()
def bits_per_sample(model, loader, device: torch.device) -> tuple[float, float]:
    """``(vision_bits, text_bits)`` per sample, using one batch to read token counts."""
    model.eval()
    batch = to_device(next(iter(loader)), device)
    v_F, _ = model.vision.forward_client(batch["pixel_values"])
    t_F, _ = model.text.forward_client(batch["input_ids"], batch["attention_mask"])
    return (
        compressor_bits(model.v_compressor, v_F.shape[1], v_F.shape[-1]),
        compressor_bits(model.t_compressor, t_F.shape[1], t_F.shape[-1]),
    )


@torch.no_grad()
def mean_text_tokens(loader) -> float:
    """Average number of non-padding text tokens per sample (attention-mask ones)."""
    total, n = 0, 0
    for batch in loader:
        mask = batch["attention_mask"]
        total += int(mask.sum())
        n += mask.shape[0]
    return total / max(n, 1)


def real_token_bits(padded_bits: float, n_positions: int, mean_real_tokens: float) -> float:
    """Text uplink bits when only real tokens are sent (roadmap M4).

    Every compressor's cost is linear in the token count, so the bits for
    ``mean_real_tokens`` tokens are the padded bits scaled by ``mean_real_tokens / n_positions``.
    The server masks padding positions, so they never need to be sent.
    """
    return padded_bits * min(mean_real_tokens, n_positions) / n_positions
