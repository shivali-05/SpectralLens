"""Unit tests for RQ1 visualization plots and markdown report generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spectrallens.evaluation.analysis import compute_paired_comparisons, summarize_with_ci
from spectrallens.visualization.reports import (
    generate_rq1_report,
    holm_adjust,
    plot_ap_comparison,
    plot_paired_deltas,
)


def _make_toy_results_dir(base_dir: Path) -> Path:
    rows = []
    for seed in range(6):
        for sig in ["single_sinusoid", "multi_sinusoid"]:
            for anom in [
                "point_spike",
                "amplitude_change",
                "frequency_shift",
                "local_frequency_insertion",
            ]:
                for rep, base_ap in [("temporal", 0.70), ("spectral", 0.85), ("hybrid", 0.84)]:
                    ap = min(1.0, base_ap + 0.01 * seed)
                    rows.append(
                        {
                            "signal": sig,
                            "anomaly": anom,
                            "difficulty": "default",
                            "seed": seed,
                            "representation": rep,
                            "detector": "isolation_forest",
                            "window_size": 128,
                            "window_step": 8,
                            "prevalence": 0.0333,
                            "point_average_precision": ap,
                            "roc_auc": 0.99,
                            "event_hit": True,
                            "f1": 0.80,
                        }
                    )
                rows.append(
                    {
                        "signal": sig,
                        "anomaly": anom,
                        "difficulty": "default",
                        "seed": seed,
                        "representation": "temporal",
                        "detector": "random_score",
                        "window_size": 128,
                        "window_step": 8,
                        "prevalence": 0.0333,
                        "point_average_precision": 0.0333,
                        "roc_auc": 0.50,
                        "event_hit": False,
                        "f1": 0.0,
                    }
                )
                rows.append(
                    {
                        "signal": sig,
                        "anomaly": anom,
                        "difficulty": "default",
                        "seed": seed,
                        "representation": "temporal",
                        "detector": "robust_z",
                        "window_size": 128,
                        "window_step": 8,
                        "prevalence": 0.0333,
                        "point_average_precision": 0.50,
                        "roc_auc": 0.75,
                        "event_hit": True,
                        "f1": 0.40,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(base_dir / "results.csv", index=False)
    summarize_with_ci(df).to_csv(base_dir / "summary_ci.csv", index=False)
    compute_paired_comparisons(df).to_csv(base_dir / "paired_comparisons.csv", index=False)
    with open(base_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "experiment_id": "toy_rq1",
                "config_hash": "deadbeef",
                "runtime_seconds": 1.23,
                "total_series": 48,
                "total_runs": len(df),
                "environment": {
                    "python": "3.13.2",
                    "numpy": "2.2.3",
                    "scipy": "1.18.1",
                    "sklearn": "1.9.1",
                },
            },
            fh,
        )
    return base_dir


def test_holm_adjust_monotonic_and_bounded():
    raw = np.array([0.001, 0.02, 0.04, 0.8])
    adj = holm_adjust(raw)
    assert adj[0] == pytest.approx(0.004)
    assert adj[1] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.08)
    assert adj[3] == pytest.approx(0.8)
    assert np.all((adj >= raw) & (adj <= 1.0))


def test_plot_ap_comparison_and_paired_deltas(tmp_path: Path):
    rdir = _make_toy_results_dir(tmp_path)
    summary_ci = pd.read_csv(rdir / "summary_ci.csv")
    results_df = pd.read_csv(rdir / "results.csv")

    fig1 = plot_ap_comparison(summary_ci, rdir / "figures" / "ap.png")
    fig2 = plot_paired_deltas(results_df, rdir / "figures" / "deltas.png")

    assert fig1.exists() and fig1.stat().st_size > 5000
    assert fig2.exists() and fig2.stat().st_size > 5000


def test_generate_rq1_report_outputs_markdown_and_figures(tmp_path: Path):
    rdir = _make_toy_results_dir(tmp_path)
    report_path = generate_rq1_report(rdir)

    assert report_path.exists()
    assert (rdir / "figures" / "rq1_ap_comparison.png").exists()
    assert (rdir / "figures" / "rq1_paired_deltas.png").exists()

    text = report_path.read_text(encoding="utf-8")
    assert "toy_rq1" in text
    assert "Holm" in text
    assert "Wilcoxon p (raw / Holm)" in text
    assert "Point-spike stride-8 plateau" in text
