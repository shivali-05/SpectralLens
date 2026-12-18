# Hypotheses (pre-registered)

Written on 2026-10-12, **before any detector has been run**. Do not edit a prediction after seeing
results. Add a dated "Outcome" line beneath it instead. Predictions are expectations from signal
processing, not findings.

Reference numbers (fs = 100 Hz, base frequency 5 Hz, period = 20 samples): FFT bin width is
`df = fs / W`, so W=32 -> 3.125 Hz, W=64 -> 1.56 Hz, W=128 -> 0.78 Hz, W=256 -> 0.39 Hz.

## RQ1
- **H1 (frequency shift).** Spectral and hybrid beat temporal when the shift spans about 2 bins or
  more. At W=32 a 5 -> 8 Hz shift is about 1 bin, so spectral features should *not* help there.
  At W=128 and ratio 1.2 (1 Hz, about 1.3 bins) the advantage should be small or absent.
  *Status: partially tested (W=128, ratio=1.6 supported; W=32 and ratio=1.2 pending M4).*
  *Outcome (2026-12-18, W=128, ratio=1.6 [~3.8 bins], n=30):* **Supported** in the tested >=2-bin
  regime. Spectral and hybrid beat temporal on `single_sinusoid` (0.9812 / 0.9815 vs 0.9247;
  paired delta +0.0566 / +0.0568, Wilcoxon raw p=0.00038 / 0.00067, Holm-adjusted p=0.0042 /
  0.0067, 24/30 and 20/30 wins; t-test p=0.0428 / 0.0176 raw, 0.470 / 0.211 Holm due to ceiling
  skew) and `multi_sinusoid` (0.9977 / 0.9955 vs 0.9767; delta +0.0210 / +0.0188, Wilcoxon raw
  p=0.000067 / 0.0000013, Holm p=0.00080 / 0.000030, 23/30 and 24/30 wins).
- **H2 (point spike).** Temporal is at least as good as spectral. A single sample spreads small
  energy across all bins, diluted further as W grows. *Status: partially tested (supported at W=128; W-sweep pending M4).*
  *Outcome (2026-12-18, W=128, n=30):* **Supported** at W=128. Temporal (AP 0.1250, capped at
  1/step=1/8 by stride-8 window-to-point averaging; 100% event hit) beats spectral (0.0531 single,
  0.0507 multi; paired delta -0.0719 / -0.0743, Wilcoxon raw p<=0.0000065, Holm p<=0.00012,
  0/30 spectral wins). All representations achieve 100% event hit (+-100 samples), though spectral
  peak offset is larger (median |argmax-spike|=11 vs 3 samples for temporal).
- **H3 (amplitude change).** Temporal and spectral both detect it and roughly tie, since std/range
  and spectral energy/dominant magnitude carry the same information. *Status: supported (with multi-sinusoid consistency caveat).*
  *Outcome (2026-12-18, W=128, n=30):* **Supported**. Both detect strongly (>0.96 AP, 96.7–100%
  hit): `single_sinusoid` temporal 0.9991 vs spectral 0.9949 (delta -0.0043, Wilcoxon raw p=0.000048,
  Holm p=0.00068, practical ceiling tie); `multi_sinusoid` temporal 0.9980 vs spectral 0.9642
  (delta -0.0338, Wilcoxon raw p=0.000032, Holm p=0.00048, t-test Holm p=0.710; 6/30 spectral wins
  with higher spectral variance across seeds).
- **H4 (hybrid).** Hybrid is roughly the better of the two on each anomaly type, possibly slightly
  below it from feature dilution in Isolation Forest. *Status: supported.*
  *Outcome (2026-12-18, W=128, n=30):* **Supported**. Across all 8 cells, hybrid remains within
  0.0076 mean AP of the stronger single representation while capturing both temporal spikes and
  spectral frequency shifts. Mild dilution relative to the stronger single view is observed on
  `multi_sinusoid` `frequency_shift` (hybrid 0.9955 vs spectral 0.9977; delta -0.0022, 95% t-CI
  [-0.0037, -0.0007], 8/5/17 W/T/L, raw Wilcoxon p=0.0056, Holm p=0.0502) and non-significantly on
  `single_sinusoid` `local_frequency_insertion` (0.9690 vs temporal 0.9766, delta -0.0076, Holm
  p=0.947), `amplitude_change` (-0.0003 to -0.0019, Holm p=1.000), and `point_spike` (1/30 dip:
  0.1222 vs 0.1250). On `multi_sinusoid` `local_frequency_insertion`, hybrid's higher mean (0.8952 vs
  temporal 0.8664, delta +0.0289) is non-significant (median diff -0.0017, 12/3/15 W/T/L, Wilcoxon
  raw p=0.822, Holm p=1.000).

## RQ3
- **H5 (locality).** For local frequency insertion, detection with global-window features degrades
  as d/W shrinks (watch d/W below about 0.25). Local STFT or sliding-window spectral comparison
  recovers it. *Status: untested (RQ3 / M5; previewed in M3).*
  *Outcome (2026-12-18, M3 W=128, d=50 -> d/W=0.391):* Even at d/W=0.391, global spectral alone
  (0.8427 single, 0.7614 multi) trails temporal (0.9766, 0.8664; Holm p=0.00003 on single, p=0.177
  on multi), motivating M4/M5 locality tests.

## Controls that must hold before trusting any result
- Random-score baseline: AP close to prevalence.
  *Outcome (2026-12-18, n=30):* **Passed**. Random AP tracks prevalence (0.0004–0.0575 across
  cells with prevalence 0.00017–0.0333; event hit 0–3.3%).
- Null series (no anomaly): scores on the test split are indistinguishable from calibration scores.
  *Outcome (2026-12-18, n=30 x 2 signals x 3 reps):* **Consistent with no drift (not proof of
  equivalence)**. Overlapping windows (step=8) violate KS independence (raw KS p<0.05 in 13–17/30
  seeds despite near-identical mean scores, e.g. -0.0307 vs -0.0312). On non-overlapping windows
  (step=128, n_cal=15, n_test=46), KS fails to reject (median p=0.313–0.655, p<0.05 in 0–3/30
  seeds); empirical null test FPR at q=0.99 is 2.3–3.1% (expected variance from small n_cal, D-002).
  Non-rejection of KS does not prove distributional equivalence; unit test `test_null_series_ap_is_nan`
  passes.
- Easy case (e.g. spike at 8 sigma, temporal features): clearly above chance, otherwise the pipeline
  is broken.
  *Outcome (2026-12-18, n=10):* **Passed**. Temporal IF on 8-sigma spike achieves 100% event hit
  and mean AP 0.1250 vs prevalence 0.00017 (748x chance).
