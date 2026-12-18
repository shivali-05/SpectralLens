"""Statistical analysis utilities for paired representation experiments.

Computes summary tables with Student-t confidence intervals and paired
representation comparisons (paired differences, win/tie/loss counts,
Wilcoxon signed-rank and paired t-test p-values).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from spectrallens.features import (
    N_HYBRID_FEATURES,
    N_SPECTRAL_FEATURES,
    N_TEMPORAL_FEATURES,
)

N_FEATURES_BY_REP: dict[str, int] = {
    "temporal": N_TEMPORAL_FEATURES,
    "spectral": N_SPECTRAL_FEATURES,
    "hybrid": N_HYBRID_FEATURES,
}


def _t_ci_half_width(values: np.ndarray, confidence: float = 0.95) -> float:
    """Return half-width of the two-sided Student-t confidence interval."""
    n = len(values)
    if n <= 1:
        return 0.0
    std = float(np.std(values, ddof=1))
    if std == 0.0:
        return 0.0
    alpha = 1.0 - confidence
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return t_crit * std / float(np.sqrt(n))


def summarize_with_ci(
    df: pd.DataFrame,
    group_cols: list[str] | None = None,
    metric: str = "point_average_precision",
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Aggregate per-run results into mean, std, confidence interval, and median/IQR.

    Args:
        df: Results DataFrame (e.g. loaded from ``results.csv``).
        group_cols: Columns defining each experimental cell.
            Defaults to ``["signal", "anomaly", "representation", "detector"]``.
        metric: Numeric column to summarize.
        confidence: Confidence level for the Student-t interval (default 0.95).

    Returns:
        Summary DataFrame with one row per cell.
    """
    if group_cols is None:
        group_cols = ["signal", "anomaly", "representation", "detector"]

    valid = df[df[metric].notna()].copy()
    if len(valid) == 0:
        return pd.DataFrame(
            columns=[
                *group_cols,
                "n_features",
                "n_seeds",
                "prevalence",
                "mean",
                "std",
                "ci_half_width",
                "ci_low",
                "ci_high",
                "median",
                "iqr",
                "event_hit_rate",
                "mean_roc_auc",
                "mean_f1",
            ]
        )

    rows: list[dict[str, Any]] = []
    for keys, grp in valid.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys, strict=True))

        vals = grp[metric].to_numpy(dtype=np.float64)
        n = len(vals)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        half_w = _t_ci_half_width(vals, confidence=confidence)
        q25, median_val, q75 = np.quantile(vals, [0.25, 0.50, 0.75])

        rep = row.get("representation")
        det = row.get("detector")
        if det == "isolation_forest" and rep in N_FEATURES_BY_REP:
            row["n_features"] = N_FEATURES_BY_REP[str(rep)]
        else:
            row["n_features"] = pd.NA

        row["n_seeds"] = n
        row["prevalence"] = (
            float(grp["prevalence"].mean()) if "prevalence" in grp.columns else np.nan
        )
        row["mean"] = mean_val
        row["std"] = std_val
        row["ci_half_width"] = half_w
        row["ci_low"] = mean_val - half_w
        row["ci_high"] = mean_val + half_w
        row["median"] = float(median_val)
        row["iqr"] = float(q75 - q25)
        row["event_hit_rate"] = (
            float(grp["event_hit"].mean()) if "event_hit" in grp.columns else np.nan
        )
        row["mean_roc_auc"] = (
            float(grp["roc_auc"].mean()) if "roc_auc" in grp.columns else np.nan
        )
        row["mean_f1"] = float(grp["f1"].mean()) if "f1" in grp.columns else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def _safe_paired_pvalues(diff: np.ndarray) -> tuple[float, float]:
    """Compute two-sided Wilcoxon signed-rank and paired t-test p-values safely."""
    n = len(diff)
    if n < 2:
        return (1.0, 1.0)

    nonzero = np.abs(diff) > 1e-12
    if not np.any(nonzero):
        return (1.0, 1.0)

    wilcoxon_res = stats.wilcoxon(diff[nonzero], zero_method="wilcox", alternative="two-sided")
    wilcoxon_p = float(wilcoxon_res.pvalue)

    std_diff = float(np.std(diff, ddof=1))
    if std_diff <= 1e-12:
        ttest_p = 0.0 if abs(float(np.mean(diff))) > 1e-12 else 1.0
    else:
        ttest_res = stats.ttest_1samp(diff, popmean=0.0, alternative="two-sided")
        ttest_p = float(ttest_res.pvalue)

    return (wilcoxon_p, ttest_p)


def compute_paired_comparisons(
    df: pd.DataFrame,
    detector: str = "isolation_forest",
    metric: str = "point_average_precision",
    group_cols: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    confidence: float = 0.95,
    tie_tol: float = 1e-12,
) -> pd.DataFrame:
    """Compute paired seed-by-seed metric differences between representations.

    Args:
        df: Results DataFrame containing ``seed``, ``representation``, ``detector``,
            and ``metric``.
        detector: Detector name to filter on (default ``"isolation_forest"``).
        metric: Metric column to compare.
        group_cols: Columns defining each scenario (default ``["signal", "anomaly"]``).
        pairs: List of ``(rep_a, rep_b)`` pairs computing ``rep_a - rep_b``. Defaults to
            ``[("spectral", "temporal"), ("hybrid", "temporal"), ("hybrid", "spectral")]``.
        confidence: Confidence level for paired difference CI.
        tie_tol: Tolerance within which two paired scores count as a tie.

    Returns:
        DataFrame with one row per ``(scenario, rep_a, rep_b)`` comparison.
    """
    if group_cols is None:
        group_cols = ["signal", "anomaly"]
    if pairs is None:
        pairs = [
            ("spectral", "temporal"),
            ("hybrid", "temporal"),
            ("hybrid", "spectral"),
        ]

    sub = df[(df["detector"] == detector) & df[metric].notna()].copy()
    if len(sub) == 0:
        return pd.DataFrame(
            columns=[
                *group_cols,
                "comparison",
                "rep_a",
                "rep_b",
                "n_pairs",
                "mean_a",
                "mean_b",
                "mean_diff",
                "std_diff",
                "ci_half_width",
                "ci_low",
                "ci_high",
                "median_diff",
                "wins_a",
                "ties",
                "losses_a",
                "wilcoxon_p",
                "ttest_p",
            ]
        )

    rows: list[dict[str, Any]] = []
    for keys, grp in sub.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        pivot = grp.pivot(index="seed", columns="representation", values=metric)

        for rep_a, rep_b in pairs:
            if rep_a not in pivot.columns or rep_b not in pivot.columns:
                continue
            paired = pivot[[rep_a, rep_b]].dropna()
            if len(paired) == 0:
                continue

            a = paired[rep_a].to_numpy(dtype=np.float64)
            b = paired[rep_b].to_numpy(dtype=np.float64)
            diff = a - b
            n = len(diff)

            mean_diff = float(np.mean(diff))
            std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
            half_w = _t_ci_half_width(diff, confidence=confidence)
            wilcoxon_p, ttest_p = _safe_paired_pvalues(diff)

            row: dict[str, Any] = dict(zip(group_cols, keys, strict=True))
            row.update(
                {
                    "comparison": f"{rep_a} - {rep_b}",
                    "rep_a": rep_a,
                    "rep_b": rep_b,
                    "n_pairs": n,
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "mean_diff": mean_diff,
                    "std_diff": std_diff,
                    "ci_half_width": half_w,
                    "ci_low": mean_diff - half_w,
                    "ci_high": mean_diff + half_w,
                    "median_diff": float(np.median(diff)),
                    "wins_a": int(np.sum(diff > tie_tol)),
                    "ties": int(np.sum(np.abs(diff) <= tie_tol)),
                    "losses_a": int(np.sum(diff < -tie_tol)),
                    "wilcoxon_p": wilcoxon_p,
                    "ttest_p": ttest_p,
                }
            )
            rows.append(row)

    return pd.DataFrame(rows)
