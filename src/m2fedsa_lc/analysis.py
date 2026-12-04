"""Summarise sweep results: summary table, 3-panel rate-accuracy figure, headline findings."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
ALPHA_STYLES = {
    0.1: ("#DC2626", "very non-IID"),
    0.5: ("#7C3AED", "non-IID"),
    1.0: ("#2563EB", "near-IID"),
}


def load_results(path) -> list[dict[str, Any]]:
    with open(path) as f:
        return json.load(f)


def summarize(results: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per (config, mode); centralized seeds (``_s<seed>`` tags) are pooled."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in results:
        base = "_".join(r["tag"].split("_")[:-1]) if r["mode"] == "centralized" else r["tag"]
        groups[(base, r["mode"])].append(r)

    rows = []
    for (base, mode), runs in sorted(groups.items()):
        aucs = [r["final_best_val_auc"] for r in runs]
        accs = [r["final_final_acc"] for r in runs]
        lifts = [r["final_dkts_lift"] for r in runs if r.get("final_dkts_lift") is not None]
        rows.append(
            {
                "config": base,
                "mode": mode,
                "kind": runs[0]["kind"],
                "n_seeds": len(runs),
                "uplink_kbits": runs[0]["uplink_bits_total"] / 1000.0,
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else float("nan"),
                "acc_mean": float(np.mean(accs)),
                "dkts_lift_mean": float(np.mean(lifts)) if lifts else float("nan"),
                "trainable_params": runs[0]["trainable_params"],
            }
        )
    df = pd.DataFrame(rows)
    uncompressed = df.loc[df["kind"] == "none", "uplink_kbits"]
    baseline = uncompressed.iloc[0] if len(uncompressed) else float("nan")
    df.insert(5, "compression_ratio", baseline / df["uplink_kbits"])
    return df.sort_values(["mode", "uplink_kbits"], ascending=[True, False]).reset_index(drop=True)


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
) -> str:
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

    lines.append("\n4. Federated degradation by method:")
    for m in methods:
        c = _row(df, m, "centralized")
        if c is None:
            continue
        parts = []
        for a in alphas:
            row = _row(df, _fed_key(m, a, n_clients))
            if row is not None:
                parts.append(f"β={a}: {-(c['auc_mean'] - row['auc_mean']) * 100:+.2f}pts")
        lines.append(f"   {DISPLAY.get(m, (m, m))[1]:<14}: {' | '.join(parts)}")

    lines.append("\n5. DKTS lift (centralized, mean over seeds):")
    for m in methods:
        c = _row(df, m, "centralized")
        if c is not None:
            lines.append(f"   {DISPLAY.get(m, (m, m))[1]:<14}: {c['dkts_lift_mean'] * 100:+.2f} AUC pts")
    return "\n".join(lines)


def analyze(results_path, out_dir) -> pd.DataFrame:
    """Write ``summary.csv`` and ``rate_accuracy.{png,pdf}`` to ``out_dir``; print findings."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = summarize(load_results(results_path))
    print(f"Loaded results from {results_path}\n\n=== FULL SUMMARY ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    df.to_csv(out_dir / "summary.csv", index=False)
    fig_path = plot_rate_accuracy(df, out_dir / "rate_accuracy.png")
    print(f"\nSaved → {out_dir / 'summary.csv'}, {fig_path} (and .pdf)\n")
    print(headline_findings(df))
    return df
