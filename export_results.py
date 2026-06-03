#!/usr/bin/env python3
"""
Export one presentable report file from a pruning results JSON.

Writes a single Excel workbook (default) or CSV with clearly labelled tables.

Example:
  python export_results.py results/resnet_prune_1.json
  python export_results.py results/resnet_prune_1.json --out tables/resnet_prune_1_report.xlsx
  python export_results.py results/resnet_prune_1.json --format csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from prune_runner.registry import ensure_project_on_path
from prune_runner.results.export_csv import export_results_report
from prune_runner.viz.load import load_results, stem_from_results


def main() -> None:
    ensure_project_on_path()
    parser = argparse.ArgumentParser(
        description="Export one structured report from a results JSON file.",
    )
    parser.add_argument("results", help="Path to results/*.json")
    parser.add_argument(
        "--out",
        default=None,
        help="Output file path (default: tables/<stem>_report.xlsx)",
    )
    parser.add_argument(
        "--format",
        choices=("xlsx", "csv", "auto"),
        default="auto",
        help="Report format (default: xlsx if openpyxl installed, else csv)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config for dataset class counts (default: metadata.config_path)",
    )
    args = parser.parse_args()

    results_path = Path(args.results).expanduser().resolve()
    data = load_results(results_path)
    stem = stem_from_results(data, results_path)

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
    else:
        ext = ".csv" if args.format == "csv" else ".xlsx"
        out_path = results_path.parent.parent / "tables" / f"{stem}_report{ext}"

    prefer_xlsx = args.format in ("auto", "xlsx")
    if args.format == "csv":
        prefer_xlsx = False
        if out_path.suffix == ".xlsx":
            out_path = out_path.with_suffix(".csv")

    saved = export_results_report(
        results_path,
        out_path=out_path,
        config_path=args.config,
        prefer_xlsx=prefer_xlsx,
    )
    print(f"Report written to {saved}")


if __name__ == "__main__":
    main()
