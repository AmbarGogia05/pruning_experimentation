#!/usr/bin/env python3
"""
Plot metrics from experiment results JSON files.

Single run (one round):
  python plot_results.py results/resnet_prune_1.json

Multi-round trajectory (one JSON, linear ratio steps) — auto sweep-style plots:
  python plot_results.py results/my_trajectory.json

Multi-file sweep (importance × ratio):
  python plot_results.py results/l1_10.json results/l1_20.json --sweep
  python plot_results.py results/*.json --sweep --study-name simpsons
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from prune_runner.registry import ensure_project_on_path
from prune_runner.viz.load import load_results
from prune_runner.viz.plots import plot_experiment, plot_experiment_comparison
from prune_runner.viz.rounds_plot import plot_trajectory_from_json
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


def _round_count(path: Path) -> int:
    return len(load_results(path).get("rounds") or [])


def _use_sweep_mode(paths: list[Path], force_sweep: bool) -> bool:
    if force_sweep:
        return True
    if len(paths) > 1:
        return True
    return any(_round_count(p) >= 2 for p in paths)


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
        help="Force sweep-style plots (auto-on for 2+ files or multi-round JSON)",
    )
    parser.add_argument(
        "--study-name",
        default=None,
        help="Subfolder for sweep plots (default: file stem if one multi-round JSON, else 'sweep')",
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
        help="Also emit last-round single-run bar charts when using sweep mode",
    )
    parser.add_argument(
        "--no-trajectory-extra",
        action="store_true",
        help="Skip trajectory_* plots for multi-round JSON (sweep PNGs still generated)",
    )
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()

    paths = _expand_paths(args.results)
    if not paths:
        raise SystemExit("No result files matched.")

    out_dir = Path(args.out)

    if args.compare:
        if len(paths) < 2:
            raise SystemExit("--compare requires at least two result files")
        out = out_dir / "comparison.png" if out_dir.suffix != ".png" else out_dir
        saved = plot_experiment_comparison(paths, out_path=out, dpi=args.dpi)
        print(f"Wrote {saved}")
        return

    if _use_sweep_mode(paths, args.sweep):
        study_name = args.study_name
        if study_name is None:
            if len(paths) == 1 and _round_count(paths[0]) >= 2:
                study_name = paths[0].stem
            else:
                study_name = "sweep"
        saved = plot_sweep_study(
            paths,
            out_dir=out_dir,
            study_name=study_name,
            reference_importance=args.reference_importance,
            dpi=args.dpi,
        )
        print(f"Sweep '{study_name}' ({len(paths)} file(s), expanded from rounds where applicable):")
        for p in saved:
            print(f"  {p}")

        if not args.no_trajectory_extra:
            for path in paths:
                if _round_count(path) >= 2:
                    traj_dir = out_dir / path.stem / "trajectory"
                    extra = plot_trajectory_from_json(path, out_dir=traj_dir, dpi=args.dpi)
                    print(f"Trajectory plots for {path.name}:")
                    for p in extra:
                        print(f"  {p}")

        if args.also_single:
            for path in paths:
                single_saved = plot_experiment(path, out_dir=out_dir / path.stem, dpi=args.dpi)
                print(f"{path.name} (single-run charts):")
                for p in single_saved:
                    print(f"  {p}")
        return

    for path in paths:
        saved = plot_experiment(path, out_dir=out_dir / path.stem, dpi=args.dpi)
        print(f"{path.name}:")
        for p in saved:
            print(f"  {p}")


if __name__ == "__main__":
    main()
