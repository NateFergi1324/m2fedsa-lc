"""Training objective: DKTS + cross-entropy + reconstruction + rate.

Stage 2 implements Eq. 6 of the proposal::

    l = lambda_0 (l_ce + l_ce,f) + lambda_1 l_ftran + lambda_2 l_dtran
        + lambda_3 l_recon + beta l_rate + l_aux

Stage 1 drops the DKTS transfer terms and uses unit weight on the CE terms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import Config


def _cos_match(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """1 - cosine similarity, mean-pooling the wider tensor down to the narrower width."""
    if a.size(-1) != b.size(-1):
        if a.size(-1) < b.size(-1):
            a, b = b, a
        usable = (a.size(-1) // b.size(-1)) * b.size(-1)
        a = a[..., :usable].reshape(a.size(0), b.size(-1), -1).mean(dim=-1)
    return 1 - F.cosine_similarity(a, b, dim=-1).mean()


def compute_losses(
    out: dict[str, torch.Tensor], label: torch.Tensor, cfg: Config, stage: int
) -> tuple[torch.Tensor, dict[str, float]]:
    if cfg.task == "binary":

        def ce(logit, y):
            return F.cross_entropy(logit, y)

        def soft(logit):
            return F.softmax(logit, dim=-1)
    else:

        def ce(logit, y):
            return F.binary_cross_entropy_with_logits(logit, y)

        def soft(logit):
            return torch.sigmoid(logit)

    l_ce = 0.5 * (ce(out["y_hat_v"], label) + ce(out["y_hat_t"], label))
    l_ce_f = ce(out["y_hat_f"], label)
    zero = torch.tensor(0.0, device=label.device)

    if stage == 2:
        half = out["F_tilde"].size(-1) // 2
        F_tilde_v = out["F_tilde"][:, :half]
        F_tilde_t = out["F_tilde"][:, half:]
        l_ftran = 0.5 * (_cos_match(out["F_ddot_v"], F_tilde_v) + _cos_match(out["F_ddot_t"], F_tilde_t))

        y_f, y_v, y_t = soft(out["y_hat_f"]), soft(out["y_hat_v"]), soft(out["y_hat_t"])
        if cfg.task == "binary":
            kl_v = F.kl_div(torch.log(y_v + 1e-8), y_f.detach(), reduction="batchmean")
            kl_t = F.kl_div(torch.log(y_t + 1e-8), y_f.detach(), reduction="batchmean")
        else:
            kl_v = F.binary_cross_entropy(y_v, y_f.detach())
            kl_t = F.binary_cross_entropy(y_t, y_f.detach())
        l_dtran = 0.5 * (kl_v + kl_t) / (l_ce_f.detach() + l_ce.detach() + 1e-6)
    else:
        l_ftran = zero
        l_dtran = zero

    l_recon = out["recon_loss"]
    l_rate = out["rate_loss"]
    l_aux = out.get("aux_loss", zero)  # VQ commitment

    if stage == 1:
        total = l_ce + l_ce_f + cfg.lambda_3 * l_recon + cfg.beta * l_rate + l_aux
    else:
        total = (
            cfg.lambda_0 * (l_ce + l_ce_f)
            + cfg.lambda_1 * l_ftran
            + cfg.lambda_2 * l_dtran
            + cfg.lambda_3 * l_recon
            + cfg.beta * l_rate
            + l_aux
        )

    def item(t):
        return float(t.detach()) if torch.is_tensor(t) else float(t)

    components = {
        "ce": item(l_ce),
        "ce_f": item(l_ce_f),
        "ftran": item(l_ftran),
        "dtran": item(l_dtran),
        "recon": item(l_recon),
        "rate": item(l_rate),
        "aux": item(l_aux),
        "total": item(total),
    }
    return total, components
