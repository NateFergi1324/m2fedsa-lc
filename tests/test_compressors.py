import math

import pytest
import torch

from m2fedsa_lc.bitrate import compressor_bits
from m2fedsa_lc.models import (
    ContinuousCompressor,
    IdentityCompressor,
    RandomLinearProjection,
    UniformQuantizer,
    VQCompressor,
    build_compressor_pair,
)

B, L, D = 2, 5, 24


@pytest.fixture
def F_dot():
    torch.manual_seed(0)
    return torch.randn(B, L, D, requires_grad=True)


@pytest.mark.parametrize(
    "module",
    [
        IdentityCompressor(D),
        ContinuousCompressor(D, k=4),
        VQCompressor(D, K=8, code_dim=6),
        UniformQuantizer(D, n_bits=4),
        RandomLinearProjection(D, k=4),
    ],
    ids=["identity", "continuous", "vq", "quant", "rlp"],
)
def test_four_tuple_and_shapes(module, F_dot):
    z, F_hat, rate, aux = module(F_dot)
    assert F_hat.shape == F_dot.shape
    assert rate.ndim == 0 and aux.ndim == 0
    assert torch.isfinite(F_hat).all()


def test_identity_is_passthrough(F_dot):
    z, F_hat, rate, aux = IdentityCompressor(D)(F_dot)
    assert z is F_dot and F_hat is F_dot
    assert rate.item() == 0 and aux.item() == 0


def test_continuous_bottleneck_dim(F_dot):
    z, *_ = ContinuousCompressor(D, k=4)(F_dot)
    assert z.shape == (B, L, 4)


def test_vq_indices_and_straight_through(F_dot):
    vq = VQCompressor(D, K=8, code_dim=6)
    vq.train()
    idx, F_hat, rate, aux = vq(F_dot)
    assert idx.shape == (B, L) and idx.dtype == torch.long
    assert idx.min() >= 0 and idx.max() < 8
    assert rate.item() == pytest.approx(math.log2(8))
    (F_hat.sum() + aux).backward()
    assert F_dot.grad is not None and F_dot.grad.abs().sum() > 0


def test_vq_ema_updates_only_in_training(F_dot):
    vq = VQCompressor(D, K=8, code_dim=6)
    before = vq.codebook.clone()
    vq.eval()
    vq(F_dot)
    assert torch.equal(vq.codebook, before)
    vq.train()
    vq(F_dot)
    assert not torch.equal(vq.codebook, before)


def test_uniform_quantizer_levels(F_dot):
    q, F_hat, rate, _ = UniformQuantizer(D, n_bits=2)(F_dot)
    assert q.min() >= 0 and q.max() <= 3
    assert torch.equal(q, q.round())
    assert rate.item() == 2


def test_rlp_is_frozen():
    rlp = RandomLinearProjection(D, k=4)
    assert not any(p.requires_grad for p in rlp.parameters())


def test_build_compressor_pair():
    assert build_compressor_pair("none") == (None, None)
    v, t = build_compressor_pair("variant_a", k=4)
    assert isinstance(v(D), ContinuousCompressor) and v(D).k == 4
    assert isinstance(build_compressor_pair("pca", k=4)[0](D), RandomLinearProjection)
    with pytest.raises(ValueError):
        build_compressor_pair("bogus")


@pytest.mark.parametrize(
    "make, v_bits, t_bits",
    [
        (lambda d: IdentityCompressor(d), 2_408_448, 2_359_296),
        (lambda d: UniformQuantizer(d, 8), 602_112, 589_824),
        (lambda d: ContinuousCompressor(d, 64), 401_408, 196_608),
        (lambda d: VQCompressor(d, K=128), 1_372, 672),
    ],
    ids=["B1", "quant8", "variant_a_k64", "variant_b_K128"],
)
def test_bits_match_reported_uplink(make, v_bits, t_bits):
    # Real cut shapes: Swin 196 tokens x 384 dims, RoBERTa 96 tokens x 768 dims.
    assert compressor_bits(make(384), 196, 384) == pytest.approx(v_bits)
    assert compressor_bits(make(768), 96, 768) == pytest.approx(t_bits)
