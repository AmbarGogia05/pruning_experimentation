#!/usr/bin/env python3
"""
Plot metrics from experiment results JSON files.

Single run:
  python plot_results.py results/resnet_prune_1.json

Sweep (importance × ratio):
  python plot_results.py results/l1_10.json results/l1_20.json results/l2_10.json --sweep
  python plot_results.py results/simpsons/*.json --sweep --study-name simpsons_resnet18
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from prune_runner.registry import ensure_project_on_path
from prune_runner.viz.plots import plot_experiment, plot_experiment_comparison
from prune_runner.viz.sweep import plot_sweep_study


def _expand_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(Path(pattern).expanduser())))
        if matches:
            paths.extend(Path(m).resolve() for m in matches)
        else:
            paths.append(Path(pattern).expanduser().resolve())
    return paths


def main() -> None:
    ensure_project_on_path()
    parser = argparse.ArgumentParser(description="Plot pruning experiment results JSON.")
    parser.add_argument(
        "results",
        nargs="+",
        help="Result JSON path(s) or glob (e.g. results/simpsons/*.json)",
    )
    parser.add_argument(
        "--out",
        default="figures",
        help="Output directory (default: figures/)",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Treat inputs as a study sweep (importance × ratio heatmaps and curves)",
    )
    parser.add_argument(
        "--study-name",
        default="sweep",
        help="Subfolder name under --out for sweep plots",
    )
    parser.add_argument(
        "--reference-importance",
        default=None,
        help="Full importance id for diff heatmaps (default: first in sweep)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Bar chart comparing stage top-1 across runs (not a full sweep)",
    )
    parser.add_argument(
        "--also-single",
        action="store_true",
        help="With --sweep, also emit per-run single-run figures",
    )
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()

    paths = _expand_paths(args.results)
    if not paths:
        raise SystemExit("No result files matched.")

    out_dir = Path(args.out)

    if args.sweep or (len(paths) > 1 and not args.compare):
        if args.compare:
            raise SystemExit("Use either --sweep or --compare, not both.")
        saved = plot_sweep_study(
            paths,
            out_dir=out_dir,
            study_name=args.study_name,
            reference_importance=args.reference_importance,
            dpi=args.dpi,
        )
        print(f"Sweep '{args.study_name}' ({len(paths)} runs):")
        for p in saved:
            print(f"  {p}")
        if args.also_single:
            for path in paths:
                stem = path.stem
                single_saved = plot_experiment(path, out_dir=out_dir / stem, dpi=args.dpi)
                print(f"{path.name}:")
                for p in single_saved:
                    print(f"  {p}")
        return

    if args.compare:
        if len(paths) < 2:
            raise SystemExit("--compare requires at least two result files")
        out = out_dir / "comparison.png" if out_dir.suffix != ".png" else out_dir
        saved = plot_experiment_comparison(paths, out_path=out, dpi=args.dpi)
        print(f"Wrote {saved}")
        return

    for path in paths:
        stem = path.stem
        target_dir = out_dir / stem
        saved = plot_experiment(path, out_dir=target_dir, dpi=args.dpi)
        print(f"{path.name}:")
        for p in saved:
            print(f"  {p}")


if __name__ == "__main__":
    main()
