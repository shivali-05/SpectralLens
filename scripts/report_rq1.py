"""Generate publication plots and M3 Markdown report for RQ1 results.

Example:
    python scripts/report_rq1.py --results-dir results/rq1_representation_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from spectrallens.visualization.reports import generate_rq1_report


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--results-dir",
        default="results/rq1_representation_v1",
        help="Directory containing results.csv, summary_ci.csv, and paired_comparisons.csv",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Optional custom output path for REPORT.md (defaults to <results-dir>/REPORT.md)",
    )
    args = p.parse_args()

    out_path = generate_rq1_report(args.results_dir, out_path=args.out)
    rdir = Path(args.results_dir)
    print(f"Generated report: {out_path}")
    print(f"Generated figures: {rdir / 'figures' / 'rq1_ap_comparison.png'}")
    print(f"                   {rdir / 'figures' / 'rq1_paired_deltas.png'}")


if __name__ == "__main__":
    main()
