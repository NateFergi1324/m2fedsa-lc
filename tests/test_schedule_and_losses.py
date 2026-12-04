import pytest
import torch

from m2fedsa_lc.config import Config
from m2fedsa_lc.losses import _cos_match, compute_losses
from m2fedsa_lc.training import get_lr

# Values printed by the LR diagnostic cell of the original notebook.
NOTEBOOK_LR = {
    0: 1.8868e-06,
    26: 5.0943e-05,
    52: 1.0000e-04,
    53: 1.0000e-04,
    100: 9.7667e-05,
    300: 4.8066e-05,
    531: 1.0011e-06,
    532: 1.0000e-04,
    600: 9.6062e-05,
    1000: 4.4933e-06,
    1063: 1.0009e-06,
}


@pytest.mark.parametrize("step, expected", sorted(NOTEBOOK_LR.items()))
def test_lr_schedule_matches_notebook(step, expected):
    lr = get_lr(step, total_steps=1064, warmup_steps=53, base_lr=1e-4, stage2_start_step=532)
    assert lr == pytest.approx(expected, rel=1e-3)


def test_lr_never_exceeds_base():
    lrs = [get_lr(s, 1064, 53, 1e-4, stage2_start_step=532) for s in range(1064)]
    assert max(lrs) <= 1e-4 + 1e-12 and min(lrs) > 0


def _fake_out(batch=4, n_classes=2, d_v=12, d_t=8, fuse=8, seed=0):
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g, requires_grad=True)

    return {
        "y_hat_v": r(batch, n_classes),
        "y_hat_t": r(batch, n_classes),
        "y_hat_f": r(batch, n_classes),
        "F_ddot_v": r(batch, d_v),
        "F_ddot_t": r(batch, d_t),
        "F_tilde": r(batch, fuse),
        "recon_loss": torch.tensor(0.3),
        "rate_loss": torch.tensor(7.0),
        "aux_loss": torch.tensor(0.01),
    }


def test_stage1_has_no_transfer_terms():
    out = _fake_out()
    total, comps = compute_losses(out, torch.tensor([0, 1, 0, 1]), Config(), stage=1)
    assert comps["ftran"] == 0 and comps["dtran"] == 0
    cfg = Config()
    expected = comps["ce"] + comps["ce_f"] + cfg.lambda_3 * 0.3 + cfg.beta * 7.0 + 0.01
    assert total.item() == pytest.approx(expected, rel=1e-5)


def test_stage2_weights_and_backward():
    out = _fake_out()
    cfg = Config()
    total, comps = compute_losses(out, torch.tensor([0, 1, 0, 1]), cfg, stage=2)
    assert comps["ftran"] > 0 and comps["dtran"] >= 0
    expected = (
        cfg.lambda_0 * (comps["ce"] + comps["ce_f"])
        + cfg.lambda_1 * comps["ftran"]
        + cfg.lambda_2 * comps["dtran"]
        + cfg.lambda_3 * comps["recon"]
        + cfg.beta * comps["rate"]
        + comps["aux"]
    )
    assert total.item() == pytest.approx(expected, rel=1e-5)
    total.backward()
    assert out["F_ddot_v"].grad is not None


def test_cos_match_pools_wider_tensor():
    a = torch.arange(12.0).reshape(1, 12)
    b = torch.tensor([[1.0, 4.0, 7.0, 10.0]])  # mean of each group of 3 in a
    assert _cos_match(a, b).item() == pytest.approx(0.0, abs=1e-6)
    assert _cos_match(b, a).item() == pytest.approx(0.0, abs=1e-6)
