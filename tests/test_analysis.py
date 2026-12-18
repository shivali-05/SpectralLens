"""Unit tests for statistical analysis (CIs and paired representation tests)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spectrallens.evaluation.analysis import compute_paired_comparisons, summarize_with_ci


def _toy_results() -> pd.DataFrame:
    """Create a deterministic paired toy DataFrame across 10 seeds."""
    rows = []
    for seed in range(10):
        t_ap = 0.80 + 0.01 * seed
        s_ap = t_ap + 0.05  # constant +0.05 gain
        h_ap = t_ap + 0.04 + (0.002 if seed % 2 == 0 else -0.001)
        for rep, ap in [("temporal", t_ap), ("spectral", s_ap), ("hybrid", h_ap)]:
            rows.append(
                {
                    "signal": "single_sinusoid",
                    "anomaly": "frequency_shift",
                    "seed": seed,
                    "representation": rep,
                    "detector": "isolation_forest",
                    "prevalence": 0.0333,
                    "point_average_precision": ap,
                    "roc_auc": 0.99,
                    "event_hit": True,
                    "f1": 0.80,
                }
            )
        rows.append(
            {
                "signal": "single_sinusoid",
                "anomaly": "frequency_shift",
                "seed": seed,
                "representation": "temporal",
                "detector": "random_score",
                "prevalence": 0.0333,
                "point_average_precision": 0.0333,
                "roc_auc": 0.50,
                "event_hit": False,
                "f1": 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_summarize_with_ci_computes_exact_stats_and_n_features():
    df = _toy_results()
    summary = summarize_with_ci(df)

    if_spec = summary[
        (summary["detector"] == "isolation_forest") & (summary["representation"] == "spectral")
    ].iloc[0]
    assert if_spec["n_seeds"] == 10
    assert if_spec["n_features"] == 10
    assert if_spec["mean"] == pytest.approx(0.895, abs=1e-9)
    assert if_spec["ci_low"] < if_spec["mean"] < if_spec["ci_high"]

    if_hyb = summary[
        (summary["detector"] == "isolation_forest") & (summary["representation"] == "hybrid")
    ].iloc[0]
    assert if_hyb["n_features"] == 21

    rand = summary[summary["detector"] == "random_score"].iloc[0]
    assert pd.isna(rand["n_features"])


def test_summarize_with_ci_handles_empty_or_all_nan():
    df = _toy_results()
    df["point_average_precision"] = np.nan
    summary = summarize_with_ci(df)
    assert len(summary) == 0
    assert "ci_half_width" in summary.columns


def test_compute_paired_comparisons_detects_consistent_gain_without_warnings():
    df = _toy_results()
    paired = compute_paired_comparisons(df, detector="isolation_forest")

    spec_vs_temp = paired[paired["comparison"] == "spectral - temporal"].iloc[0]
    assert spec_vs_temp["n_pairs"] == 10
    assert spec_vs_temp["mean_diff"] == pytest.approx(0.05, abs=1e-12)
    assert spec_vs_temp["ci_half_width"] == pytest.approx(0.0, abs=1e-12)
    assert spec_vs_temp["wins_a"] == 10
    assert spec_vs_temp["ties"] == 0
    assert spec_vs_temp["losses_a"] == 0
    assert spec_vs_temp["wilcoxon_p"] < 0.01

    hyb_vs_temp = paired[paired["comparison"] == "hybrid - temporal"].iloc[0]
    assert hyb_vs_temp["wins_a"] == 10
    assert hyb_vs_temp["wilcoxon_p"] < 0.01
    assert hyb_vs_temp["ttest_p"] < 0.01


def test_compute_paired_comparisons_handles_exact_ties():
    rows = []
    for seed in range(6):
        for rep in ["temporal", "spectral"]:
            rows.append(
                {
                    "signal": "single_sinusoid",
                    "anomaly": "point_spike",
                    "seed": seed,
                    "representation": rep,
                    "detector": "isolation_forest",
                    "point_average_precision": 0.125,
                }
            )
    paired = compute_paired_comparisons(
        pd.DataFrame(rows),
        pairs=[("spectral", "temporal")],
    )
    row = paired.iloc[0]
    assert row["mean_diff"] == 0.0
    assert row["ties"] == 6
    assert row["wins_a"] == 0
    assert row["wilcoxon_p"] == 1.0
    assert row["ttest_p"] == 1.0
