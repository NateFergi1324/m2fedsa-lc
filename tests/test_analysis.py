"""Phase 1 measurement fixes: DKTS lift (M1), accuracy/F1/one-class (M3), real-token bits (M4), CIs (M5)."""

import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from m2fedsa_lc.analysis import (
    auc_rows,
    bootstrap_auc_ci,
    hanley_mcneil_se,
    headline_findings,
    paired_auc_diff,
    stage_metrics,
    summarize,
)
from m2fedsa_lc.bitrate import real_token_bits
from m2fedsa_lc.cli import main


def _history(s1, s2):
    return [{"epoch": i + 1, "stage": 1, "val_auc": a} for i, a in enumerate(s1)] + [
        {"epoch": len(s1) + i + 1, "stage": 2, "val_auc": a} for i, a in enumerate(s2)
    ]


def _scores(n=200, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1], n // 2)
    return labels, labels * signal + rng.normal(size=n)


def test_stage_metrics_lift_can_be_negative():
    m = stage_metrics(_history([0.60, 0.65, 0.62], [0.61, 0.63]))
    assert m["s1_final_auc"] == 0.62 and m["s1_best_auc"] == 0.65 and m["s2_best_auc"] == 0.63
    assert m["dkts_lift"] == pytest.approx(0.01)
    assert m["dkts_lift_vs_s1_best"] == pytest.approx(-0.02)
    assert m["best_from_stage1"] and m["stage2_len"] == 2

    worse = stage_metrics(_history([0.60, 0.66], [0.64]))
    assert worse["dkts_lift"] == pytest.approx(-0.02)

    tie = stage_metrics(_history([0.60, 0.65], [0.65]))
    assert tie["best_from_stage1"]  # selection keeps the earlier epoch on ties

    no_s2 = stage_metrics(_history([0.6], []))
    assert np.isnan(no_s2["dkts_lift"]) and no_s2["best_from_stage1"]


def test_auc_rows_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=(5, 300))
    scores = np.round(rng.random((5, 300)) + 0.3 * labels, 1)  # rounding creates ties
    expected = [roc_auc_score(y, s) for y, s in zip(labels, scores)]
    assert auc_rows(labels, scores) == pytest.approx(expected)
    assert np.isnan(auc_rows(np.zeros(4), np.arange(4.0))[0])


def test_bootstrap_ci_contains_auc():
    labels, scores = _scores()
    auc = roc_auc_score(labels, scores)
    lo, hi = bootstrap_auc_ci(labels, scores, n_boot=500)
    assert lo < auc < hi and hi - lo < 0.25


def test_paired_diff_identical_and_better():
    labels, good = _scores(signal=1.5, seed=0)
    _, noise = _scores(signal=0.0, seed=1)
    assert paired_auc_diff(labels, [(good, good)], n_boot=200) == (0.0, 0.0, 0.0)
    d, lo, hi = paired_auc_diff(labels, [(good, noise)], n_boot=500)
    assert d > 0 and lo > 0 and lo < d < hi


def test_hanley_mcneil_close_to_bootstrap():
    labels, scores = _scores(n=500, signal=0.8, seed=2)
    auc = roc_auc_score(labels, scores)
    lo, hi = bootstrap_auc_ci(labels, scores, n_boot=2000)
    hm_half = 1.96 * hanley_mcneil_se(auc, 250, 250)
    assert hm_half == pytest.approx((hi - lo) / 2, rel=0.2)


def test_real_token_bits():
    assert real_token_bits(96 * 7, 96, 24.0) == 24 * 7
    assert real_token_bits(96 * 7, 96, 200.0) == 96 * 7  # never more than the padded length


def _run(tag, mode, seed, kind="none", auc=0.62, acc=0.55, history=None, **extra):
    return {
        "tag": tag,
        "kind": kind,
        "mode": mode,
        "seed": seed,
        "uplink_bits_vision": 4_816_896 if kind == "none" else 1_000,
        "uplink_bits_text": 2_359_296 if kind == "none" else 960,
        "uplink_bits_total": 7_176_192 if kind == "none" else 1_960,
        "text_positions": 96,
        "trainable_params": 1,
        "final_best_val_auc": auc,
        "final_final_acc": acc,
        "final_dkts_lift": 0.03,
        "history": history if history is not None else _history([0.60, 0.62], [0.61]),
        **extra,
    }


def test_summarize_v3_style_results():
    results = [
        _run("B1_no_compression_s42", "centralized", 42, history=_history([0.60, 0.66], [0.64])),
        _run("B1_no_compression_s7", "centralized", 7, auc=0.64),
    ]
    row = summarize(results, text_tokens=24.0).iloc[0]
    assert row["ci_method"] == "hanley-mcneil"
    assert row["dkts_lift_mean"] == pytest.approx((-0.02 + -0.01) / 2)
    assert row["dkts_lift_legacy_mean"] == pytest.approx(0.03)
    assert row["n_best_from_s1"] == 2 and row["min_stage2_len"] == 1
    assert row["one_class"] is None and np.isnan(row["f1_mean"])
    assert row["acc_over_majority"] == pytest.approx(0.05)
    assert row["uplink_kbits_real"] == pytest.approx((4_816_896 + 2_359_296 / 4) / 1000)
    assert 0.03 < row["auc_dev_ci95"] < 0.07


def test_summarize_with_scores_flags_one_class():
    labels, scores = _scores()
    run = _run(
        "B1_no_compression_fed_N10_a0.1",
        "federated_N10_a0.1",
        42,
        final_scores=scores.tolist(),
        final_labels=labels.tolist(),
        final_final_f1=0.0,
        final_final_pos_rate=0.0,
        uplink_bits_text_real=2_359_296 / 2,
    )
    row = summarize([run]).iloc[0]
    assert row["ci_method"] == "bootstrap" and row["one_class"]
    assert row["uplink_kbits_real"] == pytest.approx((4_816_896 + 2_359_296 / 2) / 1000)


def test_headline_paired_tests_with_scores():
    labels, good = _scores(signal=1.5, seed=0)
    _, weak = _scores(signal=0.3, seed=1)
    extra = {"final_labels": labels.tolist(), "final_final_pos_rate": 0.5}
    results = [
        _run("B1_no_compression_s42", "centralized", 42, final_scores=good.tolist(), **extra),
        _run("VariantB_K128_s42", "centralized", 42, kind="variant_b", final_scores=weak.tolist(), **extra),
    ]
    text = headline_findings(summarize(results), results=results)
    assert "VariantB_K128 − B1 [centralized]" in text
    assert "Predictions collapsed to one class in 0 configs" in text


def test_cli_analyze_with_text_tokens(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps([_run("B1_no_compression_s42", "centralized", 42)]))
    assert main(["analyze", str(path), "--out-dir", str(tmp_path / "out"), "--text-tokens", "24"]) == 0
    assert "uplink_kbits_real" in (tmp_path / "out" / "summary.csv").read_text()


def test_cli_analyze_tolerates_missing_data_dir(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps([_run("B1_no_compression_s42", "centralized", 42)]))
    assert main(["analyze", str(path), "--out-dir", str(tmp_path / "out"), "--data-dir", str(tmp_path / "none")]) == 0
