"""Frozen backbones split at the cut layer: theta_em -> theta_le -> [cut] -> theta_he.

Everything up to and including the first ``client_frac`` of the layers lives on the
client (theta_em + theta_le); everything after lives on S_main (theta_he). A
modality adapter (MA) is added on the client side of the cut and a task adapter
(TA) on the server side, as in the M2FedSA paper.

Attribute names are kept identical to the original notebook so state-dict keys
(and the modality-aware FedAvg grouping that depends on them) are unchanged.
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from .adapters import Adapter

log = logging.getLogger(__name__)


def _freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False


def _n_client(n_layers: int, client_frac: float) -> int:
    return max(1, int(round(n_layers * client_frac)))


def _run_swin_stages(stages, hs, in_dim):
    for stage in stages:
        stage_out = stage(hs, in_dim)
        hs = stage_out[0]
        # stage_out[2] = (in_H, in_W, out_H, out_W); the next stage needs the output dims
        dims = stage_out[2]
        in_dim = (int(dims[2]), int(dims[3]))
    return hs, in_dim


class SwinSplit(nn.Module):
    """Swin split into client stages (embeddings + first stages) and server stages."""

    def __init__(self, base, client_frac: float, adapter_dim: int):
        super().__init__()
        _freeze(base)
        self.embeddings = base.embeddings
        all_layers = list(base.encoder.layers)
        n_client = _n_client(len(all_layers), client_frac)
        self.client_stages = nn.ModuleList(all_layers[:n_client])
        self.server_stages = nn.ModuleList(all_layers[n_client:])
        self.pooler = base.layernorm
        self.n_client_stages = n_client

        # Probe the real dims at the cut and at the output with a dummy forward.
        base.eval()
        cfg = base.config
        with torch.no_grad():
            dummy = torch.zeros(1, cfg.num_channels, cfg.image_size, cfg.image_size)
            hs, in_dim = self.embeddings(dummy)[:2]
            hs, in_dim = _run_swin_stages(self.client_stages, hs, tuple(in_dim))
            cut_dim = hs.shape[-1]
            hs, _ = _run_swin_stages(self.server_stages, hs, in_dim)
            out_dim = self.pooler(hs).shape[-1]

        self.cut_dim = cut_dim
        self.out_dim = out_dim
        self.ma = Adapter(cut_dim, adapter_dim)
        self.ta = Adapter(out_dim, adapter_dim)
        log.info("  Swin split: n_client_stages=%d  cut_dim=%d  out_dim=%d", n_client, cut_dim, out_dim)

    @classmethod
    def from_pretrained(cls, model_name: str, client_frac: float, adapter_dim: int) -> SwinSplit:
        from transformers import SwinModel

        return cls(SwinModel.from_pretrained(model_name), client_frac, adapter_dim)

    def forward_client(self, pixel_values):
        emb_out = self.embeddings(pixel_values)
        hs, in_dim = _run_swin_stages(self.client_stages, emb_out[0], tuple(emb_out[1]))
        hs = hs + self.ma(hs)
        return hs, in_dim

    def forward_server(self, hs, in_dim):
        hs, _ = _run_swin_stages(self.server_stages, hs, in_dim)
        hs = self.pooler(hs)
        hs = hs + self.ta(hs)
        return hs.mean(dim=1)


class RobertaSplit(nn.Module):
    """RoBERTa split into client layers (embeddings + first layers) and server layers."""

    def __init__(self, base, client_frac: float, adapter_dim: int):
        super().__init__()
        _freeze(base)
        self.embeddings = base.embeddings
        all_layers = list(base.encoder.layer)
        n_client = _n_client(len(all_layers), client_frac)
        self.client_layers = nn.ModuleList(all_layers[:n_client])
        self.server_layers = nn.ModuleList(all_layers[n_client:])
        self.hidden_size = base.config.hidden_size
        self.cut_dim = self.hidden_size
        self.out_dim = self.hidden_size
        self.ma = Adapter(self.hidden_size, adapter_dim)
        self.ta = Adapter(self.hidden_size, adapter_dim)

    @classmethod
    def from_pretrained(cls, model_name: str, client_frac: float, adapter_dim: int) -> RobertaSplit:
        from transformers import RobertaModel

        return cls(RobertaModel.from_pretrained(model_name), client_frac, adapter_dim)

    def forward_client(self, input_ids, attention_mask):
        hs = self.embeddings(input_ids=input_ids)
        ext_mask = attention_mask[:, None, None, :].to(dtype=hs.dtype)
        ext_mask = (1.0 - ext_mask) * -10000.0
        for layer in self.client_layers:
            hs = layer(hs, attention_mask=ext_mask)[0]
        hs = hs + self.ma(hs)
        return hs, ext_mask

    def forward_server(self, hs, ext_mask):
        for layer in self.server_layers:
            hs = layer(hs, attention_mask=ext_mask)[0]
        hs = hs + self.ta(hs)
        return hs[:, 0]  # CLS pooled
