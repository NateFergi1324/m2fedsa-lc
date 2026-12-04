"""Full training paths on tiny random backbones (CPU, offline)."""

import json

import pytest
import torch

from m2fedsa_lc.analysis import headline_findings, plot_rate_accuracy, summarize
from m2fedsa_lc.config import FederatedConfig
from m2fedsa_lc.experiments import ResultStore, RunSpec, get_preset, run_sweep, v3_runs
from m2fedsa_lc.training import trainable_keys

from .conftest import IMAGE_SIZE, SEQ_LEN, tiny_model_builder


def test_forward_shapes_and_frozen_backbone(cfg):
    model = tiny_model_builder(cfg, "variant_b", K=8)
    batch = 3
    out = model(
        torch.randn(batch, 3, IMAGE_SIZE, IMAGE_SIZE),
        torch.randint(3, 100, (batch, 12)),
        torch.ones(batch, 12, dtype=torch.long),
    )
    assert out["y_hat_f"].shape == (batch, 2)
    assert out["F_tilde"].shape == (batch, 2 * cfg.fusion_dim)
    keys = trainable_keys(model)
    assert not any(k.startswith("vision.embeddings") or "client_layers" in k for k in keys)
    assert any(k.startswith("vision.ma") for k in keys)
    assert {"v_compressor.codebook", "t_compressor.cluster_size"} <= keys


@pytest.mark.parametrize(
    "spec",
    [
        RunSpec("t_B1", "none"),
        RunSpec("t_A", "variant_a", {"k": 4}),
        RunSpec("t_B", "variant_b", {"K": 8}),
        RunSpec("t_Q", "quant", {"bits": 8}),
        RunSpec(
            "t_FED",
            "variant_a",
            {"k": 4},
            federated=FederatedConfig(num_clients=2, alpha=1.0, num_rounds=2, local_epochs=1, stage1_rounds=1),
        ),
    ],
    ids=lambda s: s.tag,
)
def test_run_paths(spec, cfg, loaders, device, tmp_path):
    train, val = loaders
    store = ResultStore(tmp_path / "results.json")
    failed = run_sweep([spec], cfg, train, val, device, store, model_builder=tiny_model_builder)
    assert failed == []
    r = store.results[0]
    assert r["mode"] == spec.mode
    assert 0.0 <= r["final_final_acc"] <= 1.0
    assert r["uplink_bits_total"] > 0
    assert len(r["history"]) >= 1
    # Phase 1: per-sample scores for CIs (M5), F1 and predicted-positive rate (M3), real-token bits (M4).
    assert len(r["final_scores"]) == len(r["final_labels"]) == len(val.dataset)
    assert {"final_final_f1", "final_final_pos_rate"} <= r.keys() and "val_pos_rate" in r["history"][0]
    assert r["val_mean_text_tokens"] == SEQ_LEN / 2  # SyntheticMemes masks the second half
    assert r["uplink_bits_text_real"] == pytest.approx(r["uplink_bits_text"] / 2)
    assert (tmp_path / "results_summary.csv").exists()
    json.loads((tmp_path / "results.json").read_text())


def test_sweep_resumes(cfg, loaders, device, tmp_path):
    train, val = loaders
    path = tmp_path / "r.json"
    spec = RunSpec("resume_me", "none")
    run_sweep([spec], cfg, train, val, device, ResultStore(path), model_builder=tiny_model_builder)

    def boom(*a, **k):
        raise AssertionError("should have been skipped")

    store = ResultStore(path)
    assert run_sweep([spec], cfg, train, val, device, store, model_builder=boom) == []
    assert len(store.results) == 1


def test_presets():
    runs = v3_runs()
    assert len(runs) == 24
    assert len({r.key for r in runs}) == 24
    assert runs[0].tag == "B1_no_compression_s42"
    assert runs[-1].mode == "federated_N10_a0.1"
    assert get_preset("smoke").cfg_overrides["stage1_epochs"] == 1


def _fake_result(tag, kind, mode, seed, auc, bits, lift=0.01):
    return {
        "tag": tag,
        "kind": kind,
        "mode": mode,
        "seed": seed,
        "uplink_bits_total": bits,
        "trainable_params": 1,
        "final_best_val_auc": auc,
        "final_final_acc": 0.55,
        "final_dkts_lift": lift,
    }


def test_analysis_on_fake_results(tmp_path):
    bits = {
        "B1_no_compression": ("none", 4_767_744),
        "B2_quant8": ("quant", 1_191_936),
        "VariantA_k64": ("variant_a", 598_016),
        "VariantB_K128": ("variant_b", 2_044),
    }
    results = []
    for i, (name, (kind, b)) in enumerate(bits.items()):
        for seed, jitter in zip((42, 123, 7), (0.0, 0.01, -0.01)):
            results.append(_fake_result(f"{name}_s{seed}", kind, "centralized", seed, 0.65 - 0.01 * i + jitter, b))
        for alpha in (0.1, 0.5, 1.0):
            results.append(
                _fake_result(
                    f"{name}_fed_N10_a{alpha}", kind, f"federated_N10_a{alpha}", 42, 0.60 - 0.01 * i + 0.01 * alpha, b
                )
            )
    df = summarize(results)
    assert len(df) == 16
    b1 = df[(df.config == "B1_no_compression") & (df["mode"] == "centralized")].iloc[0]
    assert b1.n_seeds == 3 and b1.compression_ratio == pytest.approx(1.0)
    vb = df[(df.config == "VariantB_K128") & (df["mode"] == "centralized")].iloc[0]
    assert vb.compression_ratio == pytest.approx(4_767_744 / 2_044)

    path = plot_rate_accuracy(df, tmp_path / "fig.png")
    assert path.exists() and path.with_suffix(".pdf").exists()
    text = headline_findings(df)
    assert "HEADLINE FINDINGS" in text and "Variant B" in text


def test_analysis_with_missing_alpha(tmp_path):
    from m2fedsa_lc.analysis import _degradation_label

    results = [
        _fake_result(f"B1_no_compression_s{s}", "none", "centralized", s, 0.65, 4_767_744) for s in (42, 123, 7)
    ] + [_fake_result("B1_no_compression_fed_N10_a0.5", "none", "federated_N10_a0.5", 42, 0.63, 4_767_744)]
    path = plot_rate_accuracy(summarize(results), tmp_path / "partial.png")
    assert path.exists()
    assert _degradation_label(0.0) == "0.00" and _degradation_label(-0.0) == "0.00"
    assert _degradation_label(1.5) == "−1.50" and _degradation_label(-0.25) == "+0.25"
