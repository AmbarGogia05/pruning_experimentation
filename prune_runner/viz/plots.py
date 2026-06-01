from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from prune_runner.viz.heatmaps import plot_matrix_heatmap
from prune_runner.viz.load import load_results, stem_from_results
from prune_runner.viz.metrics import (
    STAGES,
    STAGE_LABELS,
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


def _plot_single_run_heatmaps(
    eval_block: dict[str, Any],
    *,
    stem: str,
    out_dir: Path,
    dpi: int,
) -> list[Path]:
    saved: list[Path] = []
    before = per_class_dict(eval_block, "before_prune")
    after_prune = per_class_dict(eval_block, "after_prune_pre_finetune")
    after_ft = per_class_dict(eval_block, "after_finetune")
    if not before:
        return saved

    classes = union_class_ids(before, after_prune, after_ft)

    if after_prune:
        drops = drop_for_classes(before, after_prune, classes)
        path = plot_matrix_heatmap(
            [[d] for d in drops],
            row_labels=classes,
            col_labels=["prune drop"],
            title=f"{stem} — per-class prune drop",
            cbar_label="drop (pp)",
            out_path=out_dir / f"{stem}_prune_drop_heatmap.png",
            dpi=dpi,
            cmap="Reds",
        )
        saved.append(path)

    if after_ft:
        post_ft_drop = drop_for_classes(before, after_ft, classes)
        path = plot_matrix_heatmap(
            [[d] for d in post_ft_drop],
            row_labels=classes,
            col_labels=["drop after finetune"],
            title=f"{stem} — per-class drop after finetune (vs before prune)",
            cbar_label="drop (pp)",
            out_path=out_dir / f"{stem}_post_ft_drop_heatmap.png",
            dpi=dpi,
            cmap="Reds",
        )
        saved.append(path)

        net = []
        for c in classes:
            if c in before and c in after_ft:
                net.append(after_ft[c] - before[c])
            else:
                net.append(float("nan"))
        path = plot_matrix_heatmap(
            [[v] for v in net],
            row_labels=classes,
            col_labels=["net Δ"],
            title=f"{stem} — net change (after finetune − before prune)",
            cbar_label="Δ accuracy (pp)",
            out_path=out_dir / f"{stem}_net_delta_heatmap.png",
            dpi=dpi,
            diverging=True,
        )
        saved.append(path)

        acc = [after_ft[c] if c in after_ft else float("nan") for c in classes]
        path = plot_matrix_heatmap(
            [[v] for v in acc],
            row_labels=classes,
            col_labels=["after finetune"],
            title=f"{stem} — per-class accuracy after finetune",
            cbar_label="accuracy (%)",
            out_path=out_dir / f"{stem}_after_ft_acc_heatmap.png",
            dpi=dpi,
            cmap="RdYlGn",
            vmin=0,
            vmax=100,
        )
        saved.append(path)

    return saved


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
    eval_block = data.get("eval") or {}

    # --- 1. Stage top-1 ---
    stage_vals = _stage_metrics(eval_block)
    if any(v is not None for v in stage_vals.values()):
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = [STAGE_LABELS[s] for s in STAGES]
        values = [stage_vals[s] if stage_vals[s] is not None else 0.0 for s in STAGES]
        ax.bar(labels, values, color=["#4c72b0", "#dd8452", "#55a868"])
        ax.set_ylabel("top1")
        ax.set_title(f"{stem} — top-1 by stage")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{stem}_stages.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append(path)

    # --- 2. Prune drop + net delta + after-ft heatmaps ---
    saved.extend(_plot_single_run_heatmaps(eval_block, stem=stem, out_dir=out_dir, dpi=dpi))

    # --- 3. Training curves ---
    finetune = data.get("finetune") or {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    any_curve = False
    for section, ax, title in (
        ("pre_adapt", axes[0], "Pre-adapt"),
        ("post_prune", axes[1], "Finetune (post-prune)"),
    ):
        epochs, losses, val_scores = _history_series(finetune, section)
        if not epochs:
            ax.set_title(f"{title} (no history)")
            ax.axis("off")
            continue
        any_curve = True
        ax.plot(epochs, losses, label="train loss", color="#4c72b0")
        if any(v is not None for v in val_scores):
            val_epochs = [e for e, v in zip(epochs, val_scores) if v is not None]
            val_vals = [v for v in val_scores if v is not None]
            ax.plot(val_epochs, val_vals, label="val top1", color="#55a868")
        ax.set_xlabel("epoch")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    if any_curve:
        fig.suptitle(f"{stem} — training curves", y=1.02)
        fig.tight_layout()
        path = out_dir / f"{stem}_training.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append(path)
    else:
        plt.close(fig)

    # --- 4. Dedicated finetune top-1 vs epoch ---
    from prune_runner.viz.metrics import RunRecord

    run = RunRecord(path=results_path, data=data, stem=stem, importance="", ratio=0.0)
    epochs, scores = finetune_top1_history(run)
    valid = [(e, s) for e, s in zip(epochs, scores) if not math.isnan(s)]
    if valid:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        es, ss = zip(*valid)
        ax.plot(es, ss, marker="o", color="#55a868")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val top1")
        ax.set_title(f"{stem} — finetune val top-1")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{stem}_top1_vs_epoch.png"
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

    # --- 6. Top-1 prune drop summary (single run) ---
    b = stage_top1(eval_block, "before_prune")
    ap = stage_top1(eval_block, "after_prune_pre_finetune")
    aft = stage_top1(eval_block, "after_finetune")
    if not math.isnan(b) and not math.isnan(ap):
        fig, ax = plt.subplots(figsize=(5, 3))
        drops = [b - ap]
        if not math.isnan(aft):
            drops.append(b - aft)
            labels = ["after prune", "after finetune"]
        else:
            labels = ["after prune"]
        ax.bar(labels[: len(drops)], drops[: len(labels)], color=["#dd8452", "#55a868"][: len(drops)])
        ax.set_ylabel("top1 drop vs before prune (pp)")
        ax.set_title(f"{stem} — top-1 drop")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{stem}_top1_drop.png"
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
    ax.set_ylabel("top1")
    ax.set_title("Experiment comparison")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
