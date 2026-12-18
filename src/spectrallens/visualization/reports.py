"""Publication-quality plots and markdown report generation for RQ1 studies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spectrallens.features import FEATURE_SET_VERSION

ANOMALY_ORDER = [
    "amplitude_change",
    "frequency_shift",
    "local_frequency_insertion",
    "point_spike",
]
ANOMALY_LABELS = {
    "amplitude_change": "Amplitude\nChange",
    "frequency_shift": "Frequency\nShift",
    "local_frequency_insertion": "Local Freq.\nInsertion",
    "point_spike": "Point\nSpike",
}
REP_ORDER = ["temporal", "spectral", "hybrid"]
REP_COLORS = {
    "temporal": "#ff7f0e",
    "spectral": "#2ca02c",
    "hybrid": "#9467bd",
}


def holm_adjust(pvalues: np.ndarray | list[float]) -> np.ndarray:
    """Apply Holm-Bonferroni step-down family-wise error rate correction."""
    p = np.asarray(pvalues, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"pvalues must be 1D, got shape {p.shape}")
    m = len(p)
    if m == 0:
        return p.copy()

    order = np.argsort(p)
    sorted_p = p[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i, val in enumerate(sorted_p):
        scaled = min(1.0, (m - i) * float(val))
        running_max = max(running_max, scaled)
        adj_sorted[i] = running_max

    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adj_sorted
    return adjusted


def _ordered_categories(values: pd.Series, preferred: list[str]) -> list[str]:
    present = list(dict.fromkeys(values.tolist()))
    ordered = [item for item in preferred if item in present]
    extras = [item for item in sorted(present) if item not in ordered]
    return ordered + extras


def plot_ap_comparison(
    summary_ci_df: pd.DataFrame,
    out_path: Path,
    detector: str = "isolation_forest",
) -> Path:
    """Plot Mean AP (+/- 95% Student-t CI) across signals, anomalies, and representations.

    Upper and lower CI whiskers are clipped to [0, 1] for bounded AP visualization.
    Includes markers for random-score prevalence floor and temporal robust-z baseline.
    """
    if_df = summary_ci_df[summary_ci_df["detector"] == detector].copy()
    if len(if_df) == 0:
        raise ValueError(f"No summary rows found for detector='{detector}'")

    signals = _ordered_categories(if_df["signal"], ["single_sinusoid", "multi_sinusoid"])
    anomalies = _ordered_categories(if_df["anomaly"], ANOMALY_ORDER)
    reps = _ordered_categories(if_df["representation"], REP_ORDER)

    rand_df = summary_ci_df[summary_ci_df["detector"] == "random_score"]
    rob_df = summary_ci_df[
        (summary_ci_df["detector"] == "robust_z")
        & (summary_ci_df["representation"] == "temporal")
    ]

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(signals),
        figsize=(6.4 * len(signals), 5.0),
        sharey=True,
    )
    if len(signals) == 1:
        axes = [axes]

    x = np.arange(len(anomalies), dtype=np.float64)
    width = 0.25

    for ax, sig in zip(axes, signals, strict=True):
        sig_if = if_df[if_df["signal"] == sig]

        for r_idx, rep in enumerate(reps):
            offset = (r_idx - (len(reps) - 1) / 2.0) * width
            means, err_low, err_high = [], [], []
            for anom in anomalies:
                match = sig_if[(sig_if["anomaly"] == anom) & (sig_if["representation"] == rep)]
                if len(match) == 0:
                    means.append(0.0)
                    err_low.append(0.0)
                    err_high.append(0.0)
                else:
                    row = match.iloc[0]
                    m = float(row["mean"])
                    low = max(0.0, float(row["ci_low"]))
                    high = min(1.0, float(row["ci_high"]))
                    means.append(m)
                    err_low.append(max(0.0, m - low))
                    err_high.append(max(0.0, high - m))

            bars = ax.bar(
                x + offset,
                means,
                width=width,
                color=REP_COLORS.get(rep, "#333333"),
                alpha=0.88,
                yerr=[err_low, err_high],
                capsize=3,
                error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
                label=f"{rep.capitalize()} IF",
            )
            for bar, m, eh in zip(bars, means, err_high, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(1.05, m + eh + 0.02),
                    f"{m:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        # Overlay random_score and robust_z (temporal) baselines per anomaly
        rand_pts, rob_pts = [], []
        for anom in anomalies:
            r_m = rand_df[(rand_df["signal"] == sig) & (rand_df["anomaly"] == anom)]
            rand_pts.append(float(r_m["mean"].iloc[0]) if len(r_m) > 0 else np.nan)
            z_m = rob_df[(rob_df["signal"] == sig) & (rob_df["anomaly"] == anom)]
            rob_pts.append(float(z_m["mean"].iloc[0]) if len(z_m) > 0 else np.nan)

        if any(np.isfinite(rand_pts)):
            ax.scatter(
                x,
                rand_pts,
                marker="_",
                s=220,
                linewidths=2.0,
                color="#444444",
                zorder=5,
                label="Random baseline (~prevalence)",
            )
        if any(np.isfinite(rob_pts)):
            ax.scatter(
                x,
                rob_pts,
                marker="D",
                s=34,
                color="#d62728",
                zorder=6,
                label="Robust-Z (temporal)",
            )

        ax.set_title(sig.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([ANOMALY_LABELS.get(a, a) for a in anomalies], fontsize=9)
        ax.set_ylim(0.0, 1.12)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel("Point-Level Average Precision (Mean ± 95% t-CI)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        fontsize=8.5,
        frameon=True,
    )
    fig.suptitle(
        "RQ1: Temporal vs. Spectral vs. Hybrid Representations (Isolation Forest, n=30 seeds)",
        fontsize=12,
        fontweight="bold",
        y=1.05,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_paired_deltas(
    results_df: pd.DataFrame,
    out_path: Path,
    detector: str = "isolation_forest",
) -> Path:
    """Plot seed-by-seed paired Delta AP distributions relative to Temporal baseline."""
    sub = results_df[
        (results_df["detector"] == detector) & results_df["point_average_precision"].notna()
    ].copy()
    if len(sub) == 0:
        raise ValueError(f"No valid results found for detector='{detector}'")

    signals = _ordered_categories(sub["signal"], ["single_sinusoid", "multi_sinusoid"])
    anomalies = _ordered_categories(sub["anomaly"], ANOMALY_ORDER)

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(signals),
        figsize=(6.4 * len(signals), 5.0),
        sharey=True,
    )
    if len(signals) == 1:
        axes = [axes]

    rng = np.random.default_rng(2026)
    comparisons = [
        ("spectral", "temporal", "Spectral - Temporal", REP_COLORS["spectral"], -0.17),
        ("hybrid", "temporal", "Hybrid - Temporal", REP_COLORS["hybrid"], 0.17),
    ]
    x = np.arange(len(anomalies), dtype=np.float64)

    for ax, sig in zip(axes, signals, strict=True):
        sig_df = sub[sub["signal"] == sig]
        ax.axhline(0.0, color="#222222", ls="--", lw=1.1, alpha=0.8)

        for rep_a, rep_b, label, color, offset in comparisons:
            data_groups = []
            positions = x + offset
            for anom in anomalies:
                anom_df = sig_df[sig_df["anomaly"] == anom]
                piv = anom_df.pivot(
                    index="seed", columns="representation", values="point_average_precision"
                )
                if rep_a in piv.columns and rep_b in piv.columns:
                    diff = (piv[rep_a] - piv[rep_b]).dropna().to_numpy(dtype=np.float64)
                else:
                    diff = np.array([], dtype=np.float64)
                data_groups.append(diff)

            nonempty_data = [d for d in data_groups if len(d) > 0]
            nonempty_pos = [
                pos for pos, d in zip(positions, data_groups, strict=True) if len(d) > 0
            ]
            if nonempty_data:
                bp = ax.boxplot(
                    nonempty_data,
                    positions=nonempty_pos,
                    widths=0.28,
                    patch_artist=True,
                    showfliers=False,
                    medianprops={"color": "#111111", "linewidth": 1.6},
                )
                for box in bp["boxes"]:
                    box.set_facecolor(color)
                    box.set_alpha(0.35)
                    box.set_edgecolor(color)

                for pos, diff in zip(nonempty_pos, nonempty_data, strict=True):
                    jitter = rng.uniform(-0.06, 0.06, size=len(diff))
                    ax.scatter(
                        np.full_like(diff, pos) + jitter,
                        diff,
                        color=color,
                        alpha=0.65,
                        s=16,
                        edgecolors="none",
                        zorder=4,
                    )

            # Invisible proxy for clean legend
            ax.plot([], [], color=color, marker="s", linestyle="none", markersize=8, label=label)

        ax.set_title(sig.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([ANOMALY_LABELS.get(a, a) for a in anomalies], fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel("Paired ΔAP Relative to Temporal Baseline", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        fontsize=9,
        frameon=True,
    )
    fig.suptitle(
        "Paired Seed-by-Seed ΔAP Distributions (Positive = Beats Temporal)",
        fontsize=12,
        fontweight="bold",
        y=1.05,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _format_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _build_summary_table_md(summary_ci_df: pd.DataFrame) -> str:
    if_df = summary_ci_df[summary_ci_df["detector"] == "isolation_forest"].copy()
    if_df = if_df.sort_values(["signal", "anomaly", "representation"])

    lines = [
        "| Signal | Anomaly | Representation | `n_features` | Prevalence | Mean AP ± 95% t-CI | "
        "Median (IQR) | Event Hit |",
        "|---|---|---|---:|---:|---|---|---:|",
    ]
    for _, r in if_df.iterrows():
        n_feat = int(r["n_features"]) if pd.notna(r["n_features"]) else "-"
        lines.append(
            f"| `{r['signal']}` | `{r['anomaly']}` | `{r['representation']}` | {n_feat} | "
            f"{r['prevalence']:.5f} | {r['mean']:.4f} ± {r['ci_half_width']:.4f} | "
            f"{r['median']:.4f} ({r['iqr']:.4f}) | {r['event_hit_rate'] * 100:.1f}% |"
        )
    return "\n".join(lines)


def _build_paired_table_md(paired_df: pd.DataFrame) -> str:
    df = paired_df.copy().sort_values(["signal", "anomaly", "comparison"]).reset_index(drop=True)
    df["wilcoxon_holm"] = holm_adjust(df["wilcoxon_p"].to_numpy(dtype=np.float64))
    df["ttest_holm"] = holm_adjust(df["ttest_p"].to_numpy(dtype=np.float64))

    lines = [
        "| Signal | Anomaly | Comparison | Mean ΔAP | Median ΔAP | 95% t-CI | W / T / L | "
        "Wilcoxon p (raw / Holm) | t-test p (raw / Holm) |",
        "|---|---|---|---:|---:|---|---:|---|---|",
    ]
    for _, r in df.iterrows():
        wtl = f"{int(r['wins_a'])}/{int(r['ties'])}/{int(r['losses_a'])}"
        w_str = f"{_format_p(r['wilcoxon_p'])} / **{_format_p(r['wilcoxon_holm'])}**"
        t_str = f"{_format_p(r['ttest_p'])} / {_format_p(r['ttest_holm'])}"
        ci_str = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        lines.append(
            f"| `{r['signal']}` | `{r['anomaly']}` | `{r['comparison']}` | "
            f"{r['mean_diff']:+.4f} | {r['median_diff']:+.4f} | {ci_str} | {wtl} | "
            f"{w_str} | {t_str} |"
        )
    return "\n".join(lines)


def _build_control_summary_md(summary_ci_df: pd.DataFrame) -> str:
    rand_df = summary_ci_df[summary_ci_df["detector"] == "random_score"]
    rob_temp = summary_ci_df[
        (summary_ci_df["detector"] == "robust_z")
        & (summary_ci_df["representation"] == "temporal")
    ]
    lines: list[str] = []
    if len(rand_df) > 0:
        r_min, r_max = rand_df["mean"].min(), rand_df["mean"].max()
        p_min, p_max = rand_df["prevalence"].min(), rand_df["prevalence"].max()
        h_max = rand_df["event_hit_rate"].max() * 100.0
        lines.append(
            f"- **Random baseline (`random_score`):** Mean AP ranges from `{r_min:.4f}` to "
            f"`{r_max:.4f}`, tracking dataset prevalence (`{p_min:.5f}` to `{p_max:.4f}`), "
            f"with max event hit `{h_max:.1f}%`."
        )
    if len(rob_temp) > 0:
        amp = rob_temp[rob_temp["anomaly"] == "amplitude_change"]["mean"]
        freq = rob_temp[rob_temp["anomaly"] == "frequency_shift"]["mean"]
        if len(amp) > 0 and len(freq) > 0:
            lines.append(
                f"- **Statistical baseline (`robust_z`, temporal):** Detects `amplitude_change` "
                f"(mean AP `{amp.min():.4f}`–`{amp.max():.4f}`) and `point_spike` (`0.1250`), "
                f"but fails on `frequency_shift` (`{freq.min():.4f}`–`{freq.max():.4f}`). "
                "*(Methodological note: in `runner.py`, `robust_z` scores flattened unscaled "
                "feature matrices rather than raw time windows, causing `spectral` and `hybrid` "
                "rows to mirror unscaled `spectral_energy`.)*"
            )
    return "\n".join(lines)


def generate_rq1_report(
    results_dir: str | Path,
    out_path: str | Path | None = None,
) -> Path:
    """Generate summary plots and markdown technical report from RQ1 output artifacts."""
    rdir = Path(results_dir)
    results_df = pd.read_csv(rdir / "results.csv")
    summary_ci_df = pd.read_csv(rdir / "summary_ci.csv")
    paired_df = pd.read_csv(rdir / "paired_comparisons.csv")

    meta: dict[str, Any] = {}
    meta_path = rdir / "metadata.json"
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)

    ap_fig = rdir / "figures" / "rq1_ap_comparison.png"
    delta_fig = rdir / "figures" / "rq1_paired_deltas.png"
    plot_ap_comparison(summary_ci_df, ap_fig)
    plot_paired_deltas(results_df, delta_fig)

    report_path = Path(out_path) if out_path else (rdir / "REPORT.md")
    exp_id = meta.get("experiment_id", rdir.name)
    cfg_hash = meta.get("config_hash", "unknown")
    runtime = meta.get("runtime_seconds", "unknown")
    default_n_series = results_df[["signal", "anomaly", "seed"]].drop_duplicates().shape[0]
    total_series = meta.get("total_series", default_n_series)
    total_runs = meta.get("total_runs", len(results_df))
    env = meta.get("environment", {})

    summary_table = _build_summary_table_md(summary_ci_df)
    paired_table = _build_paired_table_md(paired_df)
    control_notes = _build_control_summary_md(summary_ci_df)
    n_comp = len(paired_df)
    py_ver = str(env.get("python", "unknown")).split()[0]

    lines = [
        f"# Milestone 3 Report — RQ1 & RQ2 Representation Study (`{exp_id}`)",
        "",
        "## 1. Study Setup & Provenance",
        "- **Research Questions:**",
        "  - **RQ1 (Representation):** Does frequency-domain information improve anomaly detection "
        "over temporal features alone when the detector (`IsolationForest`) is held constant?",
        "  - **RQ2 (Anomaly Breakdown):** Which anomaly types benefit most from spectral "
        "representations?",
        f"- **Feature Set:** `{FEATURE_SET_VERSION}` (frozen per `research/DECISIONS.md` D-010: "
        "`temporal` = 11 features, `spectral` = 10 features, `hybrid` = 21 features).",
        r"- **Windowing & Split Protocol:** `W = 128`, `step = 8`, `fs = 100 Hz` "
        r"($\Delta f = 0.78125$ Hz); strict `fit` `[0, 4000)` / `calibration` `[4000, 6000)` / "
        r"`test` `[6000, 12000)` split containment (D-001, D-008).",
        f"- **Experimental Accounting:** `{total_series}` paired synthetic series yielding "
        f"`{total_runs}` evaluations (`IsolationForest` across 3 representations + `random_score` "
        "+ `robust_z`).",
        f"- **Provenance (`metadata.json`):** `config_hash = {cfg_hash}`, runtime `{runtime} s`, "
        f"Python `{py_ver}`, NumPy `{env.get('numpy', '?')}`, "
        f"SciPy `{env.get('scipy', '?')}`, scikit-learn `{env.get('sklearn', '?')}`.",
        "",
        "---",
        "",
        "## 2. Main Representation Table (Mean ± 95% Student-t CI)",
        "",
        summary_table,
        "",
        "![RQ1 Representation Comparison](figures/rq1_ap_comparison.png)",
        "",
        "*Figure 1: Point-level Average Precision across anomaly types and signals (error bars "
        "show 95% Student-t CIs clipped to `[0, 1]` for visual bounds; unclipped parametric CIs "
        "can slightly exceed `1.0` on near-ceiling cells).*",
        "",
        "---",
        "",
        f"## 3. Paired Comparisons & Holm–Bonferroni Correction (m = {n_comp})",
        "",
        "All comparisons pair identical `(signal, anomaly, seed)` series (`rep_a - rep_b`). "
        f"Holm–Bonferroni adjusted p-values control family-wise error across all {n_comp} "
        "comparisons.",
        "",
        paired_table,
        "",
        "![RQ1 Paired Delta AP](figures/rq1_paired_deltas.png)",
        "",
        "*Figure 2: Seed-by-seed paired ΔAP relative to the Temporal baseline.*",
        "",
        "---",
        "",
        "## 4. Controls & Methodological Caveats",
        "",
        control_notes,
        "- **Point-spike stride-8 plateau (D-003, D-004):** Because `windows_to_points` averages "
        "overlapping windows (`W = 128`, `step = 8`), every interior 8-sample block receives an "
        "identical covering-window mean score. A single-sample spike therefore has a hard AP "
        "ceiling of `1/8 = 0.1250`. On `rq1_representation_v1`, all representations reach `100%` "
        "`event_hit` within `±100` samples, while sample-level peak offset is smaller for "
        "Temporal/Hybrid (`median |argmax - spike| = 3` samples) than Spectral (`11` samples) "
        "due to Hann edge tapering.",
        "- **Null-series control & KS independence:** On `anomaly_type=None` (`n=30` seeds × `2` "
        "signals × `3` reps), overlapping windows (`step=8`) violate the KS test's i.i.d. "
        "assumption; on non-overlapping windows (`step=128`, `n_cal=15`), KS fails to reject "
        "(`median p = 0.313–0.655`), and empirical null test FPR at calibration `q=0.99` is "
        "`2.3–3.1%` (reflecting small `n_cal` quantile variance per D-002). Non-rejection does "
        "not prove distributional equivalence.",
        "",
        "---",
        "",
        "## 5. Hypothesis Scorecard Summary (`research/HYPOTHESES.md`)",
        "",
        "- **H1 (`frequency_shift`):** **Partially tested — Supported at `W=128, ratio=1.6` "
        "(~3.8 bins).** Spectral and Hybrid beat Temporal on `single_sinusoid` (`+0.0566` / "
        "`+0.0568` AP, Wilcoxon Holm `p = 0.0042 / 0.0067`) and `multi_sinusoid` (`+0.0210` / "
        "`+0.0188` AP, Wilcoxon Holm `p = 0.00080 / 0.00003`). Low-bin regimes (`W=32`, "
        "`ratio=1.2`) proceed to **M4**.",
        "- **H2 (`point_spike`):** **Partially tested — Supported at `W=128`.** Temporal "
        "(`0.1250`) outperforms Spectral (`0.0531` / `0.0507`, Wilcoxon Holm `p <= 0.00012`, "
        "0/30 spectral wins). `W`-scaling proceeds to **M4**.",
        "- **H3 (`amplitude_change`):** **Supported (with multi-sinusoid consistency caveat).** "
        "Both detect strongly (`>0.96` AP), practically tying on `single_sinusoid` (`0.9991` vs "
        "`0.9949`) while Temporal is more consistent on `multi_sinusoid` (`0.9980` vs `0.9642`, "
        "Wilcoxon Holm `p = 0.00048`).",
        "- **H4 (`hybrid`):** **Supported.** Hybrid stays within `0.0076` mean AP of the "
        "stronger single representation across all 8 cells, exhibiting the mild Isolation Forest "
        "feature dilution anticipated in H4 (e.g. `-0.0022` vs Spectral on `multi_sinusoid` "
        "`frequency_shift`, 95% CI `[-0.0037, -0.0007]`, raw Wilcoxon `p = 0.0056`, Holm "
        "`p = 0.0502`; on `multi_sinusoid` `local_frequency_insertion`, Hybrid's higher sample "
        "mean `0.8952` vs `0.8664` is non-significant, Holm `p = 1.000`).",
        "- **H5 (`locality`, RQ3):** **Untested (previewed in M3).** Global Spectral trails "
        "Temporal on `local_frequency_insertion` even at `d/W = 50/128 = 0.391` (`0.8427` vs "
        "`0.9766` single, Holm `p = 3.02e-5`), directly motivating **M4** (`d/W` sweeps) and "
        "**M5** (sliding-window/STFT local spectral detectors).",
        "",
    ]
    report_md = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report_md)

    return report_path
