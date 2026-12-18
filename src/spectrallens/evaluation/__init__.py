"""Evaluation and scoring components for SpectralLens."""

from spectrallens.evaluation.analysis import (
    N_FEATURES_BY_REP,
    compute_paired_comparisons,
    summarize_with_ci,
)

__all__ = [
    "N_FEATURES_BY_REP",
    "compute_paired_comparisons",
    "summarize_with_ci",
]
