"""Bottleneck adapters (MA on the client, TA on the server)."""

from __future__ import annotations

from torch import nn


class Adapter(nn.Module):
    """FC-down -> GELU -> FC-up. Matches M2FedSA Eq. 1/2.

    The up-projection is zero-initialised so ``x + adapter(x)`` starts as identity.
    """

    def __init__(self, dim_in: int, bottleneck: int = 64):
        super().__init__()
        self.down = nn.Linear(dim_in, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, dim_in)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(self.act(self.down(x)))
