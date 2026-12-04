"""Cut-layer compression modules: the M2FedSA-LC core.

Every compressor maps the client feature ``F_dot`` (B, L, D) to a 4-tuple
``(z, F_hat, rate, aux_loss)``:

* ``z``        what would be transmitted over the uplink
* ``F_hat``    the reconstruction D_phi(C_theta(F_dot)) fed to the server
* ``rate``     the rate term weighted by ``beta`` in the loss
* ``aux_loss`` an extra loss added unweighted (VQ commitment loss; 0 otherwise)

D_phi lives on the client, so the reconstruction loss is computed locally. In the
simulation it is just MSE between ``F_dot`` and ``F_hat``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn


def _scalar(value: float, like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(float(value), device=like.device)


class IdentityCompressor(nn.Module):
    """No compression: baseline B1 (plain M2FedSA)."""

    def __init__(self, dim: int, **_):
        super().__init__()
        self.bits_per_sample = dim * 32

    def forward(self, F_dot):
        zero = _scalar(0.0, F_dot)
        return F_dot, F_dot, zero, zero


class ContinuousCompressor(nn.Module):
    """Variant A: continuous MLP bottleneck of dimension ``k`` per token."""

    def __init__(self, dim: int, k: int):
        super().__init__()
        self.dim = dim
        self.k = k
        hidden = max(2 * k, dim // 2)
        self.encoder = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, k))
        self.decoder = nn.Sequential(nn.Linear(k, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.bits_per_sample = k * 32

    def forward(self, F_dot):
        z = self.encoder(F_dot)
        F_hat = self.decoder(z)
        # Rate term: the bottleneck dimension k (constant for a given module).
        return z, F_hat, _scalar(self.k, F_dot), _scalar(0.0, F_dot)


class VQCompressor(nn.Module):
    """Variant B: VQ-VAE with an EMA codebook and dead-code re-initialisation.

    Each token is projected to ``code_dim`` and snapped to one of ``K`` codes, so
    the uplink carries ``log2(K)`` bits per token. Gradients pass through the
    quantiser with the straight-through estimator.
    """

    def __init__(
        self,
        dim: int,
        K: int,
        code_dim: int = 64,
        commitment: float = 0.25,
        ema_decay: float = 0.99,
        epsilon: float = 1e-5,
    ):
        super().__init__()
        self.dim = dim
        self.K = K
        self.code_dim = code_dim
        self.commitment = commitment
        self.ema_decay = ema_decay
        self.epsilon = epsilon
        self.pre = nn.Linear(dim, code_dim)
        self.post = nn.Linear(code_dim, dim)
        embed = torch.randn(K, code_dim) * 0.1
        self.register_buffer("codebook", embed)
        self.register_buffer("cluster_size", torch.zeros(K))
        self.register_buffer("embed_avg", embed.clone())
        self.bits_per_code = math.log2(K)

    @torch.no_grad()
    def _ema_update(self, flat: torch.Tensor, onehot: torch.Tensor) -> None:
        cluster_size_new = onehot.sum(0).to(self.cluster_size.dtype)
        embed_sum = (onehot.t() @ flat).to(self.embed_avg.dtype)
        decay = self.ema_decay
        self.cluster_size.mul_(decay).add_(cluster_size_new, alpha=1 - decay)
        self.embed_avg.mul_(decay).add_(embed_sum, alpha=1 - decay)
        n = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.epsilon) / (n + self.K * self.epsilon) * n
        self.codebook.copy_(self.embed_avg / smoothed.unsqueeze(1))
        dead = self.cluster_size < 1.0
        if dead.any():
            n_dead = int(dead.sum().item())
            rand_idx = torch.randint(0, flat.size(0), (n_dead,), device=flat.device)
            self.codebook[dead] = flat[rand_idx].detach().to(self.codebook.dtype)
            self.cluster_size[dead] = 1.0

    def forward(self, F_dot):
        B, L, _ = F_dot.shape
        pre = self.pre(F_dot)
        flat = pre.reshape(B * L, self.code_dim)
        dists = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.codebook.t() + self.codebook.pow(2).sum(1)[None, :]
        idx = dists.argmin(1)
        if self.training:
            self._ema_update(flat, F.one_hot(idx, self.K).type_as(flat))

        codes = self.codebook[idx].view(B, L, self.code_dim)
        quantized = pre + (codes - pre).detach()  # straight-through estimator
        F_hat = self.post(quantized)

        commitment_loss = self.commitment * F.mse_loss(pre, codes.detach())
        commitment_loss = torch.nan_to_num(commitment_loss, nan=0.0, posinf=1.0, neginf=0.0)
        return idx.view(B, L), F_hat, _scalar(self.bits_per_code, F_dot), commitment_loss


class UniformQuantizer(nn.Module):
    """Baseline B2: non-learned uniform ``n_bits`` quantisation (per-channel min/max).

    Runs under ``no_grad``, so the server-side loss does not reach the client
    adapter through this path; only the reconstruction loss does.
    """

    def __init__(self, dim: int, n_bits: int = 8):
        super().__init__()
        self.dim = dim
        self.n_bits = n_bits
        self.levels = 2**n_bits
        self.bits_per_sample = dim * n_bits

    def forward(self, F_dot):
        with torch.no_grad():
            mn = F_dot.amin(dim=(0, 1), keepdim=True)
            mx = F_dot.amax(dim=(0, 1), keepdim=True)
            scale = (mx - mn) / (self.levels - 1)
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            q = torch.round((F_dot - mn) / scale).clamp(0, self.levels - 1)
            F_hat = q * scale + mn
        return q, F_hat, _scalar(self.n_bits, F_dot), _scalar(0.0, F_dot)


class RandomLinearProjection(nn.Module):
    """Baseline B3: fixed random orthogonal projection to ``k`` dims.

    This is a Johnson-Lindenstrauss style projection, not PCA (true PCA would be
    fitted on training activations). Older code and results call it ``pca``.
    """

    def __init__(self, dim: int, k: int):
        super().__init__()
        self.proj = nn.Linear(dim, k, bias=False)
        self.unproj = nn.Linear(k, dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)
        nn.init.orthogonal_(self.unproj.weight)
        for p in self.parameters():
            p.requires_grad = False
        self.bits_per_sample = k * 32
        self.k = k

    def forward(self, F_dot):
        z = self.proj(F_dot)
        F_hat = self.unproj(z)
        return z, F_hat, _scalar(self.k, F_dot), _scalar(0.0, F_dot)


# Backwards-compatible alias used by the original notebook.
PCACompressor = RandomLinearProjection

CompressorFactory = Callable[[int], nn.Module]

KINDS = ("none", "variant_a", "variant_b", "quant", "rlp", "pca")


def build_compressor_pair(kind: str, **kw) -> tuple[CompressorFactory | None, CompressorFactory | None]:
    """Factories ``dim -> compressor`` for the vision and text cut layers.

    ``kind`` is one of ``none``, ``variant_a`` (needs ``k``), ``variant_b`` (needs
    ``K``), ``quant`` (needs ``bits``), ``rlp``/``pca`` (needs ``k``).
    """
    if kind == "none":
        return None, None
    if kind == "variant_a":
        k = kw["k"]
        factory = lambda d: ContinuousCompressor(d, k)  # noqa: E731
    elif kind == "variant_b":
        K = kw["K"]
        factory = lambda d: VQCompressor(d, K=K)  # noqa: E731
    elif kind == "quant":
        bits = kw["bits"]
        factory = lambda d: UniformQuantizer(d, bits)  # noqa: E731
    elif kind in ("rlp", "pca"):
        k = kw["k"]
        factory = lambda d: RandomLinearProjection(d, k)  # noqa: E731
    else:
        raise ValueError(f"Unknown compressor kind {kind!r}; expected one of {KINDS}")
    return factory, factory
