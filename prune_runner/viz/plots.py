from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from prune_runner.viz.bars import plot_horizontal_drops
from prune_runner.viz.load import load_results, stem_from_results
from prune_runner.viz.metrics import (
    STAGES,
    STAGE_LABELS,
    RunRecord,
    drop_for_classes,
    finetune_top1_history,
    per_class_dict,
    primary_metric,
    stage_top1,
    union_class_ids,
)


def _stage_metrics(eval_block: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for stage in STAGES:
        val = stage_top1(eval_block, stage)
        out[stage] = None if math.isnan(val) else val
    return out


def _history_series(finetune_block: dict[str, Any], section: str) -> tuple[list[int], list[float], list[float | None]]:
    history = (finetune_block.get(section) or {}).get("history") or []
    epochs: list[int] = []
    train_loss: list[float] = []
    val_primary: list[float | None] = []
    for row in history:
        epochs.append(int(row.get("epoch", len(epochs) + 1)))
        train_loss.append(float(row.get("train_loss", 0.0)))
        val_block = row.get("val") or {}
        found = primary_metric(val_block)
        val_primary.append(found[1] if found else None)
    return epochs, train_loss, val_primary


def _plot_per_class_drops(
    eval_block: dict[str, Any],
    *,
    stem: str,
    out_dir: Path,
    dpi: int,
) -> Path | None:
    before = per_class_dict(eval_block, "before_prune")
    after_prune = per_class_dict(eval_block, "after_prune_pre_finetune")
    after_ft = per_class_dict(eval_block, "after_finetune")
    if not before:
        return None

    classes = union_class_ids(before, after_prune, after_ft)
    prune_drop = drop_for_classes(before, after_prune, classes) if after_prune else None
    post_ft_drop = drop_for_classes(before, after_ft, classes) if after_ft else None

    return plot_horizontal_drops(
        classes=classes,
        prune_drop=prune_drop,
        post_ft_drop=post_ft_drop,
        title=f"{stem} — per-class accuracy drop (percentage points)",
        out_path=out_dir / f"{stem}_per_class_drops.png",
        dpi=dpi,
    )


def plot_experiment(
    results_path: str | Path,
    *,
    out_dir: str | Path,
    dpi: int = 120,
) -> list[Path]:
    results_path = Path(results_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_results(results_path)
    stem = stem_from_results(data, results_path)
    saved: list[Path] = []

    rounds = data.get("rounds") or []
    if len(rounds) >= 2:
        from prune_runner.viz.rounds_plot import plot_trajectory_from_json

        saved.extend(
            plot_trajectory_from_json(
                results_path,
                out_dir=out_dir / "trajectory",
                dpi=dpi,
            )
        )

    eval_block = data.get("eval") or {}

    # --- 1. Stage top-1 (headline) ---
    stage_vals = _stage_metrics(eval_block)
    if any(v is not None for v in stage_vals.values()):
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = [STAGE_LABELS[s] for s in STAGES]
        values = [stage_vals[s] if stage_vals[s] is not None else 0.0 for s in STAGES]
        ax.bar(labels, values, color=["#4c72b0", "#dd8452", "#55a868"])
        ax.set_ylabel("top-1 (%)")
        ax.set_title(f"{stem} — overall accuracy by stage")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{stem}_stages.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append(path)

    # --- 2. Per-class drops (main figure for one run) ---
    drops_path = _plot_per_class_drops(eval_block, stem=stem, out_dir=out_dir, dpi=dpi)
    if drops_path:
        saved.append(drops_path)

    # --- 3. Top-1 drop summary ---
    b = stage_top1(eval_block, "before_prune")
    ap = stage_top1(eval_block, "after_prune_pre_finetune")
    aft = stage_top1(eval_block, "after_finetune")
    if not math.isnan(b) and not math.isnan(ap):
        fig, ax = plt.subplots(figsize=(5, 3))
        drops = [b - ap]
        labels = ["after prune"]
        colors = ["#dd8452"]
        if not math.isnan(aft):
            drops.append(b - aft)
            labels.append("after finetune")
            colors.append("#55a868")
        ax.bar(labels, drops, color=colors)
        ax.set_ylabel("top-1 drop (pp)")
        ax.set_title(f"{stem} — overall drop vs before prune")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{stem}_top1_drop.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append(path)

    # --- 4. Finetune val top-1 (only if history exists) ---
    run = RunRecord(path=results_path, data=data, stem=stem, importance="", ratio=0.0)
    epochs, scores = finetune_top1_history(run)
    valid = [(e, s) for e, s in zip(epochs, scores) if not math.isnan(s)]
    if valid:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        es, ss = zip(*valid)
        ax.plot(es, ss, marker="o", color="#55a868")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val top-1 (%)")
        ax.set_title(f"{stem} — finetune recovery")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{stem}_finetune_top1.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append(path)

    # --- 5. Params & FLOPs ---
    compute = data.get("compute") or {}
    model_info = data.get("model") or {}
    if compute.get("before_prune") or compute.get("after_prune"):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
        for ax, key, title in (
            (axes[0], "params", "Parameters"),
            (axes[1], "flops", "FLOPs"),
        ):
            before = compute.get("before_prune", {}).get(key) or model_info.get(f"{key}_before")
            after = compute.get("after_prune", {}).get(key) or model_info.get(f"{key}_after")
            if before is None or after is None:
                ax.axis("off")
                continue
            ax.bar(["before", "after"], [before, after], color=["#4c72b0", "#dd8452"])
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle(f"{stem} — compute", y=1.02)
        fig.tight_layout()
        path = out_dir / f"{stem}_compute.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append(path)

    return saved


def plot_experiment_comparison(
    results_paths: list[str | Path],
    *,
    out_path: str | Path,
    dpi: int = 120,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    series: list[tuple[str, dict[str, float | None]]] = []
    for rp in results_paths:
        data = load_results(rp)
        stem = stem_from_results(data, Path(rp))
        eval_block = data.get("eval") or {}
        series.append((stem, _stage_metrics(eval_block)))

    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(STAGES))
    width = 0.8 / max(len(series), 1)
    for i, (stem, stage_vals) in enumerate(series):
        offsets = [xi + (i - len(series) / 2) * width + width / 2 for xi in x]
        vals = [stage_vals[s] if stage_vals[s] is not None else 0.0 for s in STAGES]
        ax.bar(offsets, vals, width=width, label=stem)
    ax.set_xticks(list(x))
    ax.set_xticklabels([STAGE_LABELS[s] for s in STAGES])
    ax.set_ylabel("top-1 (%)")
    ax.set_title("Experiment comparison")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
