#!/usr/bin/env python3
"""
Plot metrics from experiment results JSON files.

Examples:
  python plot_results.py results/resnet_prune_1.json
  python plot_results.py results/run_a.json results/run_b.json --compare
  python plot_results.py results/resnet_prune_1.json --per-class --out figures/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from prune_runner.registry import ensure_project_on_path
from prune_runner.viz.plots import plot_experiment, plot_experiment_comparison


def main() -> None:
    ensure_project_on_path()
    parser = argparse.ArgumentParser(description="Plot pruning experiment results JSON.")
    parser.add_argument("results", nargs="+", help="Path(s) to results/*.json")
    parser.add_argument(
        "--out",
        default="figures",
        help="Output directory for plots (or file path when --compare with 2+ runs)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Overlay stage metrics for multiple result files",
    )
    parser.add_argument(
        "--per-class",
        action="store_true",
        help="Also plot per-class accuracy after finetune only (before-prune vs after-finetune comparison is always emitted when present)",
    )
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()

    paths = [Path(p).expanduser().resolve() for p in args.results]

    if args.compare:
        if len(paths) < 2:
            raise SystemExit("--compare requires at least two result files")
        out = Path(args.out)
        if out.suffix != ".png":
            out = out / "comparison.png"
        saved = plot_experiment_comparison(paths, out_path=out, dpi=args.dpi)
        print(f"Wrote {saved}")
        return

    out_dir = Path(args.out)
    for path in paths:
        stem = path.stem
        target_dir = out_dir / stem if out_dir.suffix != ".png" else out_dir.parent / stem
        if out_dir.suffix == ".png" and len(paths) == 1:
            target_dir = out_dir.parent / stem
        saved = plot_experiment(
            path,
            out_dir=target_dir,
            show_per_class=args.per_class,
            dpi=args.dpi,
        )
        print(f"{path.name}:")
        for p in saved:
            print(f"  {p}")


if __name__ == "__main__":
    main()
