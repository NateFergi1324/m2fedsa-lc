"""The full M2FedSA-LC model.

* Client: theta_em -> theta_le + MA -> C_theta -> [transmit z] -> D_phi (client copy) -> l_recon
* Server: D_phi (server copy) -> theta_he + TA -> fusion -> y_hat_f
* Per-modality classifier heads theta_c for y_hat_v / y_hat_t
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..config import Config
from .backbones import RobertaSplit, SwinSplit
from .compressors import CompressorFactory, IdentityCompressor


class M2FedSA_LC(nn.Module):
    def __init__(
        self,
        cfg: Config,
        v_compressor_fn: CompressorFactory | None = None,
        t_compressor_fn: CompressorFactory | None = None,
        num_classes: int | None = None,
        vision: SwinSplit | None = None,
        text: RobertaSplit | None = None,
    ):
        """``vision`` / ``text`` default to the pretrained backbones named in ``cfg``;
        pass pre-built split modules to use something else (e.g. tiny test models)."""
        super().__init__()
        self.cfg = cfg
        num_classes = cfg.num_classes if num_classes is None else num_classes
        if vision is None:
            vision = SwinSplit.from_pretrained(cfg.vision_model, cfg.vision_client_frac, cfg.adapter_dim)
        if text is None:
            text = RobertaSplit.from_pretrained(cfg.text_model, cfg.text_client_frac, cfg.adapter_dim)
        self.vision = vision
        self.text = text

        v_cut, t_cut = self.vision.cut_dim, self.text.cut_dim
        v_out, t_out = self.vision.out_dim, self.text.out_dim

        self.v_compressor = (v_compressor_fn or IdentityCompressor)(v_cut)
        self.t_compressor = (t_compressor_fn or IdentityCompressor)(t_cut)

        self.classifier_v = nn.Linear(v_out, num_classes)
        self.classifier_t = nn.Linear(t_out, num_classes)

        self.fusion_dim = cfg.fusion_dim
        self.v_proj = nn.Linear(v_out, self.fusion_dim)
        self.t_proj = nn.Linear(t_out, self.fusion_dim)
        fuse_dim = self.fusion_dim * 2
        self.fusion = nn.MultiheadAttention(fuse_dim, num_heads=4, batch_first=True, dropout=0.1)
        self.fusion_norm = nn.LayerNorm(fuse_dim)
        self.fusion_dropout = nn.Dropout(0.2)
        self.classifier_mm = nn.Linear(fuse_dim, num_classes)
        self.num_classes = num_classes

    def forward(self, pixel_values, input_ids, attention_mask) -> dict[str, torch.Tensor]:
        v_F_dot, v_in_dim = self.vision.forward_client(pixel_values)
        t_F_dot, t_ext_mask = self.text.forward_client(input_ids, attention_mask)

        _, v_F_hat, v_rate, v_aux = self.v_compressor(v_F_dot)
        _, t_F_hat, t_rate, t_aux = self.t_compressor(t_F_dot)

        recon_loss = 0.5 * (F.mse_loss(v_F_hat, v_F_dot) + F.mse_loss(t_F_hat, t_F_dot))
        rate_loss = 0.5 * (v_rate + t_rate)
        aux_loss = 0.5 * (v_aux + t_aux)  # VQ commitment

        v_F_ddot = self.vision.forward_server(v_F_hat, v_in_dim)
        t_F_ddot = self.text.forward_server(t_F_hat, t_ext_mask)

        y_hat_v = self.classifier_v(v_F_ddot)
        y_hat_t = self.classifier_t(t_F_ddot)

        concat = torch.cat([self.v_proj(v_F_ddot), self.t_proj(t_F_ddot)], dim=-1).unsqueeze(1)
        fused, _ = self.fusion(concat, concat, concat)
        F_tilde = self.fusion_norm(fused + concat).squeeze(1)
        y_hat_f = self.classifier_mm(self.fusion_dropout(F_tilde))

        return {
            "y_hat_v": y_hat_v,
            "y_hat_t": y_hat_t,
            "y_hat_f": y_hat_f,
            "F_ddot_v": v_F_ddot,
            "F_ddot_t": t_F_ddot,
            "F_tilde": F_tilde,
            "recon_loss": recon_loss,
            "rate_loss": rate_loss,
            "aux_loss": aux_loss,
        }

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
