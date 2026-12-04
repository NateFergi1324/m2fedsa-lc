"""Summarise sweep results: summary table, 3-panel rate-accuracy figure, headline findings.

Measurement rules (ROADMAP Phase 1):

* M1: DKTS lift is recomputed from each run's history as the best Stage-2 AUC minus
  the Stage-1 final AUC, so it can be negative. The value stored by training (max over
  *all* epochs) is kept as ``dkts_lift_legacy``.
* M3: accuracy, F1 and the predicted-positive rate sit next to AUC. Runs whose
  predictions collapse to one class are flagged.
* M4: uplink bits are also reported counting only real (non-padding) text tokens.
* M5: every AUC gets a 95% confidence interval over the dev samples: a bootstrap when
  the run stored per-sample scores, otherwise the Hanley-McNeil approximation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .bitrate import real_token_bits
from .experiments import V3_FED_ALPHAS, V3_FED_CLIENTS, V3_METHODS

DISPLAY = {
    "B1_no_compression": ("B1\nNo comp.", "B1", "#DC2626", "o", "B1: No compression"),
    "B2_quant8": ("B2\nQuant-8", "Quant-8", "#64748B", "^", "B2: Quant-8"),
    "VariantA_k64": ("Var A\nk=64", "Var-A k=64", "#0EA5E9", "s", "Variant A (k=64)"),
    "VariantB_K128": ("Var B\nK=128", "Var-B K=128", "#059669", "D", "Variant B (K=128)"),
}
KIND_STYLES = {
    "quant": {"color": "#64748B", "marker": "^", "label": "B2: Uniform 8-bit Quant."},
    "variant_a": {"color": "#0EA5E9", "marker": "o", "label": "Variant A (Continuous, k=64)"},
    "variant_b": {"color": "#059669", "marker": "s", "label": "Variant B (VQ, K=128)"},
}
# Class counts (non-hateful, hateful) assumed for the 500-sample dev split when a
# result file carries no labels (v3). Pass the real counts with ``analyze --data-dir``.
ASSUMED_DEV_COUNTS = (250, 250)
ONE_CLASS_POS_RATE = 0.05  # predicted-positive rate below this (or above 1 - this) = one class
N_BOOT = 2000

ALPHA_STYLES = {
    0.1: ("#DC2626", "very non-IID"),
    0.5: ("#7C3AED", "non-IID"),
    1.0: ("#2563EB", "near-IID"),
}


def load_results(path) -> list[dict[str, Any]]:
    with open(path) as f:
        return json.load(f)


def stage_metrics(history: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stage-wise validation AUCs and the DKTS lift from one run's history (M1).

    ``dkts_lift`` = best Stage-2 AUC − Stage-1 final AUC (negative when Stage 2 never
    gets back to where Stage 1 ended). ``best_from_stage1`` is true when the selected
    checkpoint comes from Stage 1 (selection keeps the earlier epoch on ties).
    """
    nan = float("nan")

    def aucs(stage):
        return [e["val_auc"] for e in history if e.get("stage") == stage and not np.isnan(e.get("val_auc", nan))]

    s1, s2 = aucs(1), aucs(2)
    out = {
        "s1_final_auc": s1[-1] if s1 else nan,
        "s1_best_auc": max(s1) if s1 else nan,
        "s2_best_auc": max(s2) if s2 else nan,
        "stage2_len": sum(1 for e in history if e.get("stage") == 2),
        "best_from_stage1": bool(s1) and (not s2 or max(s1) >= max(s2)),
    }
    out["dkts_lift"] = out["s2_best_auc"] - out["s1_final_auc"]
    out["dkts_lift_vs_s1_best"] = out["s2_best_auc"] - out["s1_best_auc"]
    return out


def auc_rows(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """ROC AUC of each row of ``scores`` against the matching row of ``labels``.

    Uses the rank-sum (Mann-Whitney) formula with average ranks for ties, which equals
    ``sklearn.metrics.roc_auc_score``. Rows with a single class give NaN.
    """
    from scipy.stats import rankdata

    labels = np.atleast_2d(labels)
    scores = np.atleast_2d(scores)
    ranks = rankdata(scores, axis=-1)
    pos = labels == 1
    n_pos = pos.sum(-1)
    n_neg = labels.shape[-1] - n_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = ((ranks * pos).sum(-1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return np.where((n_pos > 0) & (n_neg > 0), auc, np.nan)


def bootstrap_auc_ci(labels, scores, n_boot: int = N_BOOT, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the AUC, resampling dev samples with replacement."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    idx = np.random.default_rng(seed).integers(0, len(labels), size=(n_boot, len(labels)))
    boot = auc_rows(labels[idx], scores[idx])
    boot = boot[~np.isnan(boot)]
    tail = (1 - level) / 2 * 100
    return float(np.percentile(boot, tail)), float(np.percentile(boot, 100 - tail))


def paired_auc_diff(
    labels, pairs: Sequence[tuple[Any, Any]], n_boot: int = N_BOOT, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Mean AUC(a) − AUC(b) over ``pairs`` of score vectors on the same dev samples, with a paired bootstrap CI.

    Each bootstrap draw resamples the dev samples once and applies the same draw to
    every pair, so noise shared through the common dev set cancels in the difference.
    """
    labels = np.asarray(labels)
    idx = np.random.default_rng(seed).integers(0, len(labels), size=(n_boot, len(labels)))
    point, boot = [], []
    for a, b in pairs:
        a, b = np.asarray(a), np.asarray(b)
        point.append(auc_rows(labels, a)[0] - auc_rows(labels, b)[0])
        boot.append(auc_rows(labels[idx], a[idx]) - auc_rows(labels[idx], b[idx]))
    boot = np.nanmean(np.stack(boot), axis=0)
    tail = (1 - level) / 2 * 100
    return float(np.mean(point)), float(np.nanpercentile(boot, tail)), float(np.nanpercentile(boot, 100 - tail))


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Standard error of an AUC from ``n_pos`` positives and ``n_neg`` negatives (Hanley & McNeil, 1982)."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return float(np.sqrt(var))


def _has_scores(r: dict[str, Any]) -> bool:
    return bool(r.get("final_scores")) and bool(r.get("final_labels"))


def dev_ci(r: dict[str, Any], dev_counts: tuple[int, int] | None = None) -> tuple[float, float, str]:
    """95% CI of one run's best AUC over the dev samples, and the method used."""
    auc = r["final_best_val_auc"]
    if _has_scores(r):
        lo, hi = bootstrap_auc_ci(r["final_labels"], r["final_scores"])
        # The bootstrap is centred on the re-evaluated checkpoint, which equals the best AUC.
        return lo, hi, "bootstrap"
    n_neg, n_pos = dev_counts or ASSUMED_DEV_COUNTS
    half = 1.96 * hanley_mcneil_se(auc, n_pos, n_neg)
    return auc - half, auc + half, "hanley-mcneil"


def _majority_rate(r: dict[str, Any], dev_counts: tuple[int, int] | None) -> float:
    if r.get("final_labels"):
        y = np.asarray(r["final_labels"])
        return float(max(y.mean(), 1 - y.mean()))
    n_neg, n_pos = dev_counts or ASSUMED_DEV_COUNTS
    return max(n_neg, n_pos) / (n_neg + n_pos)


def _text_real_bits(r: dict[str, Any], text_tokens: float | None) -> float:
    if r.get("uplink_bits_text_real") is not None:
        return r["uplink_bits_text_real"]
    if text_tokens is None or "uplink_bits_text" not in r:
        return float("nan")
    positions = r.get("text_positions") or r.get("config", {}).get("max_text_length", 96)
    return real_token_bits(r["uplink_bits_text"], positions, text_tokens)


def _real_bits(r: dict[str, Any], text_tokens: float | None) -> float:
    """Uplink bits per sample with only real text tokens sent (vision is unchanged)."""
    return r.get("uplink_bits_vision", float("nan")) + _text_real_bits(r, text_tokens)


def _mean(values) -> float:
    values = [v for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


def summarize(
    results: list[dict[str, Any]],
    text_tokens: float | None = None,
    dev_counts: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """One row per (config, mode); centralized seeds (``_s<seed>`` tags) are pooled.

    ``text_tokens`` (mean real text tokens per dev sample) and ``dev_counts``
    ((non-hateful, hateful) dev counts) fill in what older result files did not record.
    """
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in results:
        base = "_".join(r["tag"].split("_")[:-1]) if r["mode"] == "centralized" else r["tag"]
        groups[(base, r["mode"])].append(r)

    rows = []
    for (base, mode), runs in sorted(groups.items()):
        aucs = [r["final_best_val_auc"] for r in runs]
        accs = [r["final_final_acc"] for r in runs]
        stages = [stage_metrics(r["history"]) for r in runs if r.get("history")]
        cis = [dev_ci(r, dev_counts) for r in runs]
        pos_rates = [r.get("final_final_pos_rate") for r in runs]
        known_rates = [p for p in pos_rates if p is not None]
        n = len(runs)
        rows.append(
            {
                "config": base,
                "mode": mode,
                "kind": runs[0]["kind"],
                "n_seeds": n,
                "uplink_kbits": runs[0]["uplink_bits_total"] / 1000.0,
                "uplink_kbits_real": _real_bits(runs[0], text_tokens) / 1000.0,
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)) if n > 1 else float("nan"),
                # Half-width of a t-interval over seeds (seed-to-seed variation only).
                "auc_seed_ci95": float(stats_t(n) * np.std(aucs, ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                # Half-width over dev samples. Seeds share the dev set, so averaging seeds does not shrink it.
                "auc_dev_ci95": float(np.mean([(hi - lo) / 2 for lo, hi, _ in cis])),
                "ci_method": cis[0][2],
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs, ddof=1)) if n > 1 else float("nan"),
                "acc_over_majority": float(np.mean([a - _majority_rate(r, dev_counts) for a, r in zip(accs, runs)])),
                "f1_mean": _mean([r.get("final_final_f1") for r in runs]),
                "pos_rate_mean": _mean(pos_rates),
                "one_class": (
                    any(p < ONE_CLASS_POS_RATE or p > 1 - ONE_CLASS_POS_RATE for p in known_rates)
                    if known_rates
                    else None
                ),
                "dkts_lift_mean": _mean([m["dkts_lift"] for m in stages]),
                "dkts_lift_vs_s1_best_mean": _mean([m["dkts_lift_vs_s1_best"] for m in stages]),
                "dkts_lift_legacy_mean": _mean([r.get("final_dkts_lift") for r in runs]),
                "n_best_from_s1": sum(m["best_from_stage1"] for m in stages) if stages else None,
                "min_stage2_len": min(m["stage2_len"] for m in stages) if stages else None,
                "trainable_params": runs[0]["trainable_params"],
            }
        )
    df = pd.DataFrame(rows)
    for col, ratio_col in (("uplink_kbits", "compression_ratio"), ("uplink_kbits_real", "compression_ratio_real")):
        uncompressed = df.loc[df["kind"] == "none", col]
        baseline = uncompressed.iloc[0] if len(uncompressed) else float("nan")
        df.insert(df.columns.get_loc(col) + 1, ratio_col, baseline / df[col])
    return df.sort_values(["mode", "uplink_kbits"], ascending=[True, False]).reset_index(drop=True)


def stats_t(n: int, level: float = 0.95) -> float:
    """Two-sided Student-t critical value for ``n`` samples."""
    from scipy.stats import t

    return float(t.ppf(1 - (1 - level) / 2, n - 1))


def _row(df: pd.DataFrame, config: str, mode: str | None = None) -> pd.Series | None:
    sel = df["config"] == config
    if mode is not None:
        sel &= df["mode"] == mode
    sub = df[sel]
    return sub.iloc[0] if len(sub) else None


def _fed_key(config: str, alpha: float, n_clients: int) -> str:
    return f"{config}_fed_N{n_clients}_a{alpha}"


def _degradation_label(v: float, _pos=None) -> str:
    """Tick label for a degradation axis: a positive drop reads as a loss (−x), a gain as +x."""
    if abs(v) < 0.005:
        return "0.00"
    return f"−{v:.2f}" if v > 0 else f"+{-v:.2f}"


def plot_rate_accuracy(
    df: pd.DataFrame,
    out_path,
    methods: Sequence[str] = tuple(m for m, _, _ in V3_METHODS),
    alphas: Sequence[float] = tuple(sorted(V3_FED_ALPHAS)),
    n_clients: int = V3_FED_CLIENTS,
):
    """Save the 3-panel figure to ``out_path`` (``.png``) and the matching ``.pdf``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=130)

    # ── Panel 1: centralized rate-accuracy curve ──
    ax = axes[0]
    cdf = df[df["mode"] == "centralized"]
    b1 = cdf[cdf["kind"] == "none"]
    if len(b1):
        b1 = b1.iloc[0]
        ax.axhline(
            b1["auc_mean"],
            color="#DC2626",
            linestyle="--",
            linewidth=2,
            label=f"B1 no-compression (ceiling = {b1['auc_mean']:.3f})",
        )
        if not np.isnan(b1["auc_std"]):  # a single seed has no spread to shade
            ax.fill_between(
                [cdf["uplink_kbits"].min() * 0.3, cdf["uplink_kbits"].max() * 3],
                b1["auc_mean"] - b1["auc_std"],
                b1["auc_mean"] + b1["auc_std"],
                color="#DC2626",
                alpha=0.10,
            )
    for kind, s in KIND_STYLES.items():
        sub = cdf[cdf["kind"] == kind]
        if len(sub):
            ax.errorbar(
                sub["uplink_kbits"],
                sub["auc_mean"],
                yerr=sub["auc_std"],
                marker=s["marker"],
                color=s["color"],
                linewidth=2,
                markersize=10,
                label=s["label"],
                capsize=4,
                capthick=1.5,
                zorder=5,
            )
    if len(cdf):
        spread = cdf["auc_std"].fillna(0)
        ax.set_ylim((cdf["auc_mean"] - spread).min() - 0.02, (cdf["auc_mean"] + spread).max() + 0.02)
    n_seeds = int(cdf["n_seeds"].max()) if len(cdf) else 0
    ax.set_xscale("log")
    if len(cdf):  # explicit limits keep the log axis valid even when only B1 is present
        ax.set_xlim(cdf["uplink_kbits"].min() * 0.3, cdf["uplink_kbits"].max() * 3)
    ax.set_xlabel("Uplink bits/sample (kbits, log scale)", fontsize=11)
    ax.set_ylabel(f"Validation AUC (mean ± std, n={n_seeds} seeds)", fontsize=11)
    ax.set_title("Centralized: Rate–Accuracy Trade-off", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)

    # Only alphas with at least one federated result get bars, legend entries and ticks.
    available = [a for a in alphas if any(_row(df, _fed_key(m, a, n_clients)) is not None for m in methods)]

    # ── Panel 2: federated bars for every alpha, centralized reference ──
    ax = axes[1]
    x = np.arange(len(methods))
    width = 0.22
    offsets = np.linspace(-(len(available) - 1) / 2, (len(available) - 1) / 2, len(available)) * width
    top = 0.5
    for i, alpha in enumerate(available):
        vals = []
        for m in methods:
            row = _row(df, _fed_key(m, alpha, n_clients))
            vals.append(row["auc_mean"] if row is not None else float("nan"))
        color, desc = ALPHA_STYLES.get(alpha, (None, ""))
        ax.bar(x + offsets[i], vals, width, color=color, alpha=0.82, label=f"Fed. β={alpha} ({desc})")
        for xi, v in zip(x + offsets[i], vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
                top = max(top, v)
    cen = []
    for m in methods:
        row = _row(df, m, "centralized")
        cen.append(row["auc_mean"] if row is not None else float("nan"))
    top = max([top] + [v for v in cen if not np.isnan(v)])
    ax.scatter(x, cen, marker="_", s=400, color="black", linewidth=3, zorder=10, label="Centralized (reference)")
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY.get(m, (m,))[0] for m in methods], fontsize=10)
    ax.set_ylabel("Validation AUC", fontsize=11)
    ax.set_title("Federated vs. Centralized (all β)", fontsize=12, fontweight="bold")
    ax.set_ylim(0.50, top + 0.03)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.4)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)  # bars sit at the bottom

    # ── Panel 3: degradation vs. alpha per method ──
    ax = axes[2]
    for m in methods:
        cen_row = _row(df, m, "centralized")
        if cen_row is None:
            continue
        xs, ys = [], []
        for a in available:
            row = _row(df, _fed_key(m, a, n_clients))
            if row is not None:
                xs.append(a)
                ys.append((cen_row["auc_mean"] - row["auc_mean"]) * 100)
        if xs:
            _, _, color, marker, label = DISPLAY.get(m, (m, m, None, "o", m))
            ax.plot(xs, ys, marker=marker, color=color, linewidth=2, markersize=9, label=label)
    ax.set_xlabel("Dirichlet β (heterogeneity)", fontsize=11)
    ax.set_ylabel("AUC Degradation vs. Centralized (pts)", fontsize=11)
    ax.set_title("Federated Degradation vs. Non-IID Level", fontsize=12, fontweight="bold")
    ax.invert_xaxis()  # larger β (closer to IID) on the left, more non-IID to the right
    ax.set_xticks(available)
    ax.set_xticklabels([f"β={a}\n({ALPHA_STYLES.get(a, (None, ''))[1]})" for a in available], fontsize=9)
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:  # empty when there are no federated runs
        ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    # Degradation is plotted as a positive drop; label it as a loss of AUC points.
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(_degradation_label))

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_path


def headline_findings(
    df: pd.DataFrame,
    methods: Sequence[str] = tuple(m for m, _, _ in V3_METHODS),
    alphas: Sequence[float] = tuple(sorted(V3_FED_ALPHAS)),
    n_clients: int = V3_FED_CLIENTS,
    results: list[dict[str, Any]] | None = None,
) -> str:
    """Plain-text findings. ``results`` (the raw run dicts) enables the per-run and paired checks."""
    lines = ["=" * 70, "HEADLINE FINDINGS", "=" * 70]
    b1 = _row(df, "B1_no_compression", "centralized")
    va = _row(df, "VariantA_k64", "centralized")
    vb = _row(df, "VariantB_K128", "centralized")
    q8 = _row(df, "B2_quant8", "centralized")

    if b1 is not None:
        lines.append(
            f"\n1. Ceiling (B1 centralized, n={b1['n_seeds']}): AUC = {b1['auc_mean']:.4f} ± {b1['auc_std']:.4f}"
        )
    if vb is not None:
        lines.append(f"\n2. Variant B (VQ, K=128): AUC = {vb['auc_mean']:.4f} ± {vb['auc_std']:.4f}")
        if b1 is not None:
            lines.append(
                f"   Uplink: {vb['uplink_kbits']:.2f} kbits  |  "
                f"{b1['uplink_kbits'] / vb['uplink_kbits']:.0f}× compression"
            )
            lines.append(f"   AUC loss vs B1: {(b1['auc_mean'] - vb['auc_mean']) * 100:.1f} pts")
    if va is not None and q8 is not None:
        ratio = q8["uplink_kbits"] / va["uplink_kbits"]
        lines.append(f"\n3. Variant A (k=64): AUC = {va['auc_mean']:.4f} ± {va['auc_std']:.4f}")
        lines.append(f"   Quant-8 at {q8['uplink_kbits']:.0f} kbits: AUC = {q8['auc_mean']:.4f} ± {q8['auc_std']:.4f}")
        lines.append(
            f"   Variant A at {va['uplink_kbits']:.0f} kbits ({ratio:.0f}× cheaper): "
            f"{(va['auc_mean'] - q8['auc_mean']) * 100:+.1f} AUC pts"
        )

    lines.append("\n4. Federated AUC change vs. centralized, by method:")
    for m in methods:
        c = _row(df, m, "centralized")
        if c is None:
            continue
        parts = []
        for a in alphas:
            row = _row(df, _fed_key(m, a, n_clients))
            if row is not None:
                flag = " (chance)" if _includes_chance(row) else ""
                parts.append(f"β={a}: {-(c['auc_mean'] - row['auc_mean']) * 100:+.2f}pts{flag}")
        lines.append(f"   {DISPLAY.get(m, (m, m))[1]:<14}: {' | '.join(parts)}")
    lines.append("   (chance) = the run's 95% dev-sample CI includes AUC 0.5.")

    lines.append("\n5. Accuracy and one-class predictions (M3):")
    near = df[df["acc_over_majority"] < 0.02]
    lines.append(
        f"   {len(near)} of {len(df)} configs have accuracy within 2 pts of always predicting the majority class"
        + (":" if len(near) else ".")
    )
    for _, r in near.iterrows():
        lines.append(f"     {r['config']} [{r['mode']}]: acc {r['acc_mean']:.3f}, AUC {r['auc_mean']:.3f}")
    collapsed = df[df["one_class"] == True]  # noqa: E712  (None = not recorded)
    if df["one_class"].isna().all():
        lines.append("   These runs did not record predicted-positive rates, so one-class collapse can't be checked.")
    else:
        lines.append(f"   Predictions collapsed to one class in {len(collapsed)} configs.")
        for _, r in collapsed.iterrows():
            lines.append(f"     {r['config']} [{r['mode']}]: predicted-positive rate {r['pos_rate_mean']:.3f}")

    lines.append("\n6. DKTS lift = best Stage-2 AUC − Stage-1 final AUC (M1), centralized mean over seeds:")
    for m in methods:
        c = _row(df, m, "centralized")
        if c is not None:
            lines.append(
                f"   {DISPLAY.get(m, (m, m))[1]:<14}: {c['dkts_lift_mean'] * 100:+.2f} pts "
                f"(vs best Stage-1 AUC {c['dkts_lift_vs_s1_best_mean'] * 100:+.2f}; "
                f"old definition {c['dkts_lift_legacy_mean'] * 100:+.2f})"
            )
    if results:
        stages = [(r, stage_metrics(r["history"])) for r in results if r.get("history")]
        fed = [x for x in stages if x[0]["mode"] != "centralized"]
        lines.append(
            f"   Best checkpoint from Stage 1 in {sum(m['best_from_stage1'] for _, m in stages)} of {len(stages)} runs "
            f"({sum(m['best_from_stage1'] for _, m in fed)} of {len(fed)} federated)."
        )
        short = [r["tag"] for r, m in stages if m["stage2_len"] == 1]
        if short:
            lines.append(f"   Stage 2 stopped after one epoch or round in {len(short)} runs: {', '.join(short)}")

    lines.append("\n7. Uncertainty (M5):")
    half = df["auc_dev_ci95"].median() * 100
    method = "bootstrap" if (df["ci_method"] == "bootstrap").all() else "Hanley-McNeil where no per-sample scores"
    lines.append(f"   One run's AUC on the dev set has a 95% CI of about ±{half:.1f} pts ({method}).")
    cen = df[df["mode"] == "centralized"]
    if len(cen) and cen["auc_std"].notna().any():
        lo, hi = cen["auc_std"].min() * 100, cen["auc_std"].max() * 100
        lines.append(f"   Seed-to-seed std of centralized AUC: {lo:.1f}–{hi:.1f} pts.")
    paired = _paired_lines(results or [], methods)
    lines.extend(paired or ["   Paired tests need per-sample scores, which runs record from this version on."])

    lines.append("\n8. Uplink counting only real text tokens (M4):")
    if df["uplink_kbits_real"].notna().any():
        for _, r in df[df["mode"] == "centralized"].iterrows():
            lines.append(
                f"   {r['config']:<18}: {r['uplink_kbits']:,.1f} → {r['uplink_kbits_real']:,.1f} kbits "
                f"({r['compression_ratio_real']:,.0f}× vs B1)"
            )
    else:
        lines.append("   Needs the mean real text-token count: run analyze with --data-dir or --text-tokens.")
    return "\n".join(lines)


def _includes_chance(row: pd.Series) -> bool:
    return bool(row["auc_mean"] - row["auc_dev_ci95"] <= 0.5)


def _paired_lines(results: list[dict[str, Any]], methods: Sequence[str]) -> list[str]:
    """Paired-bootstrap AUC differences on the shared dev samples, where per-sample scores exist.

    Compares each method with B1 in the same mode (pairing runs by seed), and each
    federated run with the same method's centralized run of the same seed.
    """
    scored = {(r["tag"], r["mode"]): r for r in results if _has_scores(r)}
    if not scored:
        return []

    def base(r):
        return "_".join(r["tag"].split("_")[:-1]) if r["mode"] == "centralized" else r["tag"].split("_fed_")[0]

    by = defaultdict(dict)  # (method, mode) -> {seed: run}
    for r in scored.values():
        by[(base(r), r["mode"])][r["seed"]] = r

    lines = ["   Paired bootstrap, AUC difference [95% CI] in pts:"]
    modes = sorted({mode for _, mode in by})
    for mode in modes:
        ref = by.get(("B1_no_compression", mode), {})
        for m in methods:
            if m == "B1_no_compression":
                continue
            runs = by.get((m, mode), {})
            seeds = sorted(set(runs) & set(ref))
            if seeds and _same_labels([runs[s] for s in seeds] + [ref[s] for s in seeds]):
                d, lo, hi = paired_auc_diff(
                    runs[seeds[0]]["final_labels"],
                    [(runs[s]["final_scores"], ref[s]["final_scores"]) for s in seeds],
                )
                lines.append(f"     {m} − B1 [{mode}]: {d * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]")
    for (m, mode), runs in sorted(by.items()):
        if mode == "centralized":
            continue
        cen = by.get((m, "centralized"), {})
        for seed, r in sorted(runs.items()):
            if seed in cen and _same_labels([r, cen[seed]]):
                d, lo, hi = paired_auc_diff(r["final_labels"], [(r["final_scores"], cen[seed]["final_scores"])])
                lines.append(
                    f"     {m} {mode} − centralized (seed {seed}): {d * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"
                )
    return lines if len(lines) > 1 else []


def _same_labels(runs: Sequence[dict[str, Any]]) -> bool:
    first = runs[0]["final_labels"]
    return all(r["final_labels"] == first for r in runs)


SUMMARY_COLUMNS = [
    "config",
    "mode",
    "n_seeds",
    "uplink_kbits",
    "auc_mean",
    "auc_std",
    "auc_dev_ci95",
    "acc_mean",
    "f1_mean",
    "dkts_lift_mean",
    "n_best_from_s1",
    "min_stage2_len",
]


def analyze(
    results_path,
    out_dir,
    text_tokens: float | None = None,
    dev_counts: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Write ``summary.csv`` (every column) and ``rate_accuracy.{png,pdf}`` to ``out_dir``; print findings.

    ``text_tokens`` and ``dev_counts`` fill in what older result files did not record;
    see ``summarize``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(results_path)
    df = summarize(results, text_tokens=text_tokens, dev_counts=dev_counts)
    print(f"Loaded {len(results)} runs from {results_path}\n\n=== SUMMARY (all columns in summary.csv) ===")
    print(df[SUMMARY_COLUMNS].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if dev_counts is None and not any(_has_scores(r) for r in results):
        n_neg, n_pos = ASSUMED_DEV_COUNTS
        print(f"\nDev-sample CIs assume {n_neg} non-hateful / {n_pos} hateful samples (--data-dir gives real counts).")
    df.to_csv(out_dir / "summary.csv", index=False)
    fig_path = plot_rate_accuracy(df, out_dir / "rate_accuracy.png")
    print(f"\nSaved → {out_dir / 'summary.csv'}, {fig_path} (and .pdf)\n")
    print(headline_findings(df, results=results))
    return df
