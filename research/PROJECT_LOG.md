# Project log

## 2026-10-12: M1 started
- Repo skeleton, packaging, CI config, seeding, config loader with inheritance and hashing.
- Protocol (fit / calibration / test) with validation.
- Synthetic generator and injector for four anomaly types plus null series; save/load with a data
  hash; dataset generation script; example plot script.
- 30 tests pass. Mutation check: the phase-continuity test separates a proper frequency shift
  (edge step ratio 1.61 vs limit 1.8) from a naive splice (4.64).
- Decisions D-001..D-008 and hypotheses H1..H5 written before any detector exists.

## 2026-10-12 (later): first real-environment run and a generator fix
- Real pytest on Python 3.13 / macOS: 30 passed. Ruff reported 4 style issues (2x B905 `zip`
  without `strict=`, 1x E501 line too long, 1x I001 import order); fixed.
- Found and fixed a flaw in frequency-shift injection (permanent phase offset after the anomaly
  for multi-component signals). See D-009. Added a regression test over every signal and anomaly
  type. Replaced a weak amplitude edge test (it passed with the ramp removed for 3 of 5 series)
  with a stronger one; mutation-checked both. Suite is now 32 tests.
- Lesson: a measurement without a control can look like evidence when it is not.

### Next
- Confirm CI is green on GitHub (ruff + pytest on 3.10 and 3.12).
- M2: windowing, point mapping, metrics, runner, following docs/WORKING_AGREEMENT.md.

## 2026-10-24: Features & Representation Pipeline (Step 2.3 & Step 2.4)
- Implemented Temporal Feature Set v1 (11 features): mean, median, std, min, max, range, iqr, slope, mean_abs_diff, std_diff, acf1.
- Implemented Leakage-Free Isolation Forest pipeline with train-only StandardScaler.
- Implemented Spectral Feature Set v1 (10 features): dominant_freq, dominant_magnitude, spectral_energy, spectral_entropy, spectral_centroid, spectral_bandwidth, band_ratio_low, band_ratio_mid, band_ratio_high, peak_count.
- Leakage control: Hann window reduces sidelobe leakage by >100x vs boxcar on off-grid frequencies.
- Implemented Hybrid representation (21 features = 11 temporal + 10 spectral) and unified `extract_features` dispatcher.
- Full test suite: 97 unit and integration tests passing with zero warnings and zero ruff lint errors.

## 2026-10-25: Experiment Runner & Orchestration (Step 2.5)
- Implemented full factorial experiment runner (`src/spectrallens/experiments/runner.py`) with paired design (identical generated series evaluated across representations).
- Added detector factory supporting Isolation Forest, RandomDetector (control), and RobustZDetector (control).
- Comprehensive tabulation: per-cell metrics (results.csv, results.json), grouped summary aggregations (summary.csv, summary.json), and D-007 provenance metadata (metadata.json).
- Implemented visual comparative plotting utility generating multi-panel diagnostic figures.
- Created CLI entry point (`scripts/run_experiment.py`) with argument parsing for seed sweeps and diagnostic plots.
- Test suite expanded to 106 tests, all passing in <8s with zero warnings and zero ruff lint errors.

## 2026-10-25: Milestone 3 Started — Feature Set v1 Frozen & Active (Step 3.1)
- Resolved DECISIONS.md D-010: Feature Set v1 formally frozen with tag `features_v1`.
- Declared `FEATURE_SET_VERSION = "v1"` in `src/spectrallens/features/__init__.py`.
- Activated `configs/experiments/rq1_representation_v1.yaml` (`status: active`).
- Added strict immutability unit test `test_feature_set_v1_frozen_and_immutable` in `tests/test_spectral.py`.
- 106 tests passing with zero warnings and zero ruff lint errors.

## 2026-10-27: FFT Foundations & Representation Study Notebook (Step 3.2)
- Created and executed `notebooks/01_fft_and_representations.ipynb` (585 KB pre-computed).
- Section 1: Visual trade-off of window size W in [32, 64, 128, 256] demonstrating bin resolution df = fs / W.
- Section 2: Spectral leakage demonstration; Hann window achieves >100x sidelobe suppression on off-grid 5.4 Hz tone.
- Section 3: Visual dissection of all 10 spectral descriptors (centroid, bandwidth, band ratios, peaks).
- Section 4: Side-by-side time vs frequency domain analysis for all 4 anomaly types against normal baseline.
- Configured ruff per-file-ignores for *.ipynb to allow sys.path bootstrap; ruff check and pytest 100% clean.

## 2026-12-18: Full 30-Seed RQ1 Experiment Sweep (Step 3.3)
- Executed `configs/experiments/rq1_representation_v1.yaml` (config hash `43b19f93`) across 2 signals x 4 anomaly types x 30 seeds = 240 series (1,680 evaluations in 131.72 s).
- Saved `results.csv`, `summary.csv`, `metadata.json`, `point_scores.json`, and 16 diagnostic figures in `results/rq1_representation_v1/`.
- Controls verified: `random_score` AP tracks dataset prevalence (0.0004–0.0575); `robust_z` fails on `frequency_shift` (AP 0.047–0.062) while spectral/hybrid Isolation Forest reach AP 0.981–0.998.

## 2026-12-18: Paired Statistical Analysis & Hypothesis Scorecard (Step 3.4)
- Implemented `src/spectrallens/evaluation/analysis.py` (`summarize_with_ci`, `compute_paired_comparisons`) and CLI `scripts/analyze_rq1.py`.
- Generated `results/rq1_representation_v1/summary_ci.csv` (with 95% Student-t CIs and `n_features`) and `paired_comparisons.csv` (seed-by-seed delta AP, win/tie/loss counts, Wilcoxon & paired t-test p-values).
- Verified null control (cal mean -0.0375 vs test mean -0.0393, median KS p=0.063) and easy 8-sigma spike control (100% hit, AP 0.1250 vs prevalence 0.00017).
- Updated `research/HYPOTHESES.md` with dated outcomes for H1–H4 and all controls without modifying pre-registered predictions.
- Added `tests/test_analysis.py` (110 tests passing, ruff clean).

## 2026-12-18: Methodological Audit, Visualizations & M3 Report (Step 3.5)
- Completed full methodological & statistical audit of RQ1 (Holm-Bonferroni across m=24 comparisons, paired bootstrap CIs vs Student-t CIs, point-spike stride-8 plateau verification from `point_scores.json`, null-control KS independence check on overlapping vs non-overlapping windows, and 240-series / 1,680-run reconciliation).
- Corrected overstated H4 and null-control KS phrasing in `research/HYPOTHESES.md` while keeping all pre-registered predictions and frozen RQ1 baseline outputs intact.
- Implemented `src/spectrallens/visualization/reports.py` (`plot_ap_comparison`, `plot_paired_deltas`, `holm_adjust`, `generate_rq1_report`), CLI `scripts/report_rq1.py`, and `tests/test_reports.py`.
- Generated `results/rq1_representation_v1/REPORT.md` and summary figures `rq1_ap_comparison.png` & `rq1_paired_deltas.png`.
- Full test suite: 113 tests passing with zero warnings and ruff lint clean. Milestone 3 complete.




