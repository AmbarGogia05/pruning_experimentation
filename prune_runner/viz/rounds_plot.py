from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from prune_runner.viz.heatmaps import plot_matrix_heatmap, ratio_label
from prune_runner.viz.load import load_results, stem_from_results
from prune_runner.viz.metrics import MISSING, run_records_from_json


def _save_fig(fig: plt.Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _rounds_sorted(data: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(data.get("rounds") or [], key=lambda r: int(r.get("round", 0)))


def _classes_from_rounds(rounds: list[dict[str, Any]], eval_initial: dict[str, Any]) -> list[str]:
    keys: set[str] = set((eval_initial.get("per_class") or {}).keys())
    for row in rounds:
        for block in (row.get("eval") or {}).values():
            if isinstance(block, dict):
                keys.update((block.get("per_class") or {}).keys())
        for drop_map in (row.get("per_class_drop") or {}).values():
            if isinstance(drop_map, dict):
                keys.update(drop_map.keys())
    return sorted(keys, key=lambda x: int(x) if str(x).isdigit() else str(x))


def plot_trajectory_from_json(
    path: str | Path,
    *,
    out_dir: str | Path,
    dpi: int = 120,
) -> list[Path]:
    """
    Sweep-style figures from one multi-round JSON (rounds[] as ratio axis).
    Complements ``plot_sweep_study`` when all points live in a single run file.
    """
    path = Path(path)
    data = load_results(path)
    rounds = _rounds_sorted(data)
    if len(rounds) < 2:
        return []

    stem = stem_from_results(data, path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    eval_initial = (data.get("eval") or {}).get("before_prune") or {}
    classes = _classes_from_rounds(rounds, eval_initial)
    ratios = [float(r["cumulative_pruning_ratio"]) for r in rounds]
    ratio_cols = [ratio_label(r) for r in ratios]

    # --- Top-1 vs cumulative ratio ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs, y_start, y_prune, y_ft = [], [], [], []
    for row in rounds:
        m = row.get("metrics") or {}
        top1 = m.get("top1") or {}
        xs.append(float(row["cumulative_pruning_ratio"]))
        y_start.append(top1.get("at_round_start"))
        y_prune.append(top1.get("after_prune"))
        y_ft.append(top1.get("after_finetune"))
    if any(v is not None for v in y_start):
        ax.plot(xs, y_start, marker="o", linestyle="-", label="at round start", color="#4c72b0")
    ax.plot(xs, y_prune, marker="o", linestyle="--", label="after prune", color="#dd8452")
    if any(v is not None for v in y_ft):
        ax.plot(xs, y_ft, marker="o", linestyle="-.", label="after finetune", color="#55a868")
    ax.set_xlabel("Cumulative prune ratio (target)")
    ax.set_ylabel("top-1 (%)")
    ax.set_title(f"{stem} — top-1 along prune trajectory")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    saved.append(_save_fig(fig, out_dir / "trajectory_top1_vs_ratio.png", dpi))

    # --- Top-1 drop vs initial ---
    fig, ax = plt.subplots(figsize=(8, 4))
    xs2, drop_prune, drop_ft = [], [], []
    for row in rounds:
        td = (row.get("metrics") or {}).get("top1_drop") or {}
        xs2.append(float(row["cumulative_pruning_ratio"]))
        drop_prune.append(td.get("after_prune_vs_initial"))
        drop_ft.append(td.get("after_finetune_vs_initial"))
    if any(v is not None for v in drop_prune):
        ax.plot(xs2, drop_prune, marker="o", label="after prune", color="#dd8452")
    if any(v is not None for v in drop_ft):
        ax.plot(xs2, drop_ft, marker="o", label="after finetune", color="#55a868")
    ax.set_xlabel("Cumulative prune ratio (target)")
    ax.set_ylabel("top-1 drop vs initial (pp)")
    ax.set_title(f"{stem} — top-1 drop vs baseline")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    saved.append(_save_fig(fig, out_dir / "trajectory_top1_drop_vs_initial.png", dpi))

    # --- Top-1 drop vs round start ---
    fig, ax = plt.subplots(figsize=(8, 4))
    xs3, drop_prune_rs, drop_ft_rs = [], [], []
    for row in rounds:
        td = (row.get("metrics") or {}).get("top1_drop") or {}
        xs3.append(float(row["cumulative_pruning_ratio"]))
        drop_prune_rs.append(td.get("after_prune_vs_round_start"))
        drop_ft_rs.append(td.get("after_finetune_vs_round_start"))
    if any(v is not None for v in drop_prune_rs):
        ax.plot(xs3, drop_prune_rs, marker="o", label="after prune", color="#dd8452")
    if any(v is not None for v in drop_ft_rs):
        ax.plot(xs3, drop_ft_rs, marker="o", label="after finetune", color="#55a868")
    ax.set_xlabel("Cumulative prune ratio (target)")
    ax.set_ylabel("top-1 drop vs round start (pp)")
    ax.set_title(f"{stem} — top-1 drop vs start of round")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    saved.append(_save_fig(fig, out_dir / "trajectory_top1_drop_vs_round_start.png", dpi))

    # --- Per-class drop heatmaps (from stored per_class_drop) ---
    for key, title, fname, cmap, div in (
        (
            "after_prune_vs_initial",
            "per-class drop after prune vs initial",
            "trajectory_prune_drop_heatmap.png",
            "Reds",
            False,
        ),
        (
            "after_finetune_vs_initial",
            "per-class drop after finetune vs initial",
            "trajectory_post_ft_drop_heatmap.png",
            "Reds",
            False,
        ),
        (
            "after_prune_vs_round_start",
            "per-class drop after prune vs round start",
            "trajectory_prune_drop_vs_round_start_heatmap.png",
            "Reds",
            False,
        ),
        (
            "after_finetune_vs_round_start",
            "per-class drop after finetune vs round start",
            "trajectory_post_ft_drop_vs_round_start_heatmap.png",
            "Reds",
            False,
        ),
    ):
        matrix: list[list[float]] = []
        for c in classes:
            row_vals: list[float] = []
            for r in rounds:
                drop_map = (r.get("per_class_drop") or {}).get(key) or {}
                row_vals.append(float(drop_map[c]) if c in drop_map else MISSING)
            matrix.append(row_vals)
        saved.append(
            plot_matrix_heatmap(
                matrix,
                row_labels=classes,
                col_labels=ratio_cols,
                title=f"{stem} — {title}",
                cbar_label="drop (pp)",
                out_path=out_dir / fname,
                dpi=dpi,
                cmap=cmap,
                diverging=div,
            )
        )

    # --- Per-class accuracy after finetune (absolute) ---
    matrix = []
    for c in classes:
        row_vals = []
        for r in rounds:
            pc = (r.get("metrics") or {}).get("per_class_accuracy", {}).get("after_finetune")
            if pc is None:
                pc = (r.get("eval") or {}).get("after_finetune", {}).get("per_class")
            row_vals.append(float(pc[c]) if pc and c in pc else MISSING)
        matrix.append(row_vals)
    saved.append(
        plot_matrix_heatmap(
            matrix,
            row_labels=classes,
            col_labels=ratio_cols,
            title=f"{stem} — per-class accuracy after finetune",
            cbar_label="accuracy (%)",
            out_path=out_dir / "trajectory_after_ft_acc_heatmap.png",
            dpi=dpi,
            cmap="RdYlGn",
            vmin=0,
            vmax=100,
        )
    )

    # --- CSV ---
    csv_path = out_dir / "trajectory_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "round",
                "cumulative_pruning_ratio",
                "top1_at_round_start",
                "top1_after_prune",
                "top1_after_finetune",
                "top1_drop_after_prune_vs_initial",
                "top1_drop_after_finetune_vs_initial",
            ]
        )
        for row in rounds:
            m = row.get("metrics") or {}
            top1 = m.get("top1") or {}
            td = m.get("top1_drop") or {}
            writer.writerow(
                [
                    row.get("round"),
                    row.get("cumulative_pruning_ratio"),
                    top1.get("at_round_start"),
                    top1.get("after_prune"),
                    top1.get("after_finetune"),
                    td.get("after_prune_vs_initial"),
                    td.get("after_finetune_vs_initial"),
                ]
            )
    saved.append(csv_path)

    return saved


def plot_trajectory_sweep_equivalent(
    path: str | Path,
    *,
    out_dir: str | Path,
    study_name: str | None = None,
    dpi: int = 120,
) -> list[Path]:
    """Same PNG set as multi-file ``--sweep``, from one multi-round JSON."""
    from prune_runner.viz.sweep import plot_sweep_runs

    path = Path(path)
    runs = run_records_from_json(path)
    if not runs:
        return []
    name = study_name or f"{stem_from_results(load_results(path), path)}_trajectory"
    return plot_sweep_runs(runs, out_dir=out_dir, study_name=name, dpi=dpi)
