from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prune_runner.viz.heatmaps import plot_matrix_heatmap, ratio_label
from prune_runner.viz.metrics import (
    MISSING,
    STAGES,
    STAGE_LABELS,
    RunRecord,
    class_order_by_mean_drop,
    collect_sweep_runs,
    drop_for_classes,
    finetune_top1_history,
    group_by_importance,
    per_class_dict,
    stored_per_class_drop,
    short_importance,
    stage_top1,
    summarize_class_drops,
    union_class_ids,
    unique_importances,
    unique_ratios,
)


def _save_fig(fig: plt.Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sweep_runs(
    runs: list[RunRecord],
    *,
    out_dir: str | Path,
    study_name: str = "sweep",
    reference_importance: str | None = None,
    dpi: int = 120,
) -> list[Path]:
    if not runs:
        return []

    out_dir = Path(out_dir) / study_name
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    classes = class_order_by_mean_drop(runs)
    ratios = unique_ratios(runs)
    importances = unique_importances(runs)
    ratio_cols = [ratio_label(r) for r in ratios]
    by_imp = group_by_importance(runs)

    # --- 1. Top-1 vs ratio (absolute, all stages) ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    stage_styles = {"before_prune": "-", "after_prune_pre_finetune": "--", "after_finetune": "-."}
    stage_colors = {"before_prune": "#4c72b0", "after_prune_pre_finetune": "#dd8452", "after_finetune": "#55a868"}
    for imp in importances:
        imp_runs = by_imp[imp]
        for stage in STAGES:
            ys = []
            xs = []
            for r in ratios:
                match = [x for x in imp_runs if x.ratio == r]
                if match:
                    xs.append(r)
                    val = stage_top1(match[0].eval_block, stage)
                    ys.append(val if not math.isnan(val) else np.nan)
            if xs:
                label = f"{short_importance(imp)} · {STAGE_LABELS[stage]}"
                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    linestyle=stage_styles[stage],
                    color=stage_colors[stage],
                    alpha=0.85 if imp == importances[0] else 0.55,
                    label=label,
                )
    ax.set_xlabel("Prune ratio")
    ax.set_ylabel("top1")
    ax.set_title(f"{study_name} — top-1 vs prune ratio")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2, loc="best")
    fig.tight_layout()
    saved.append(_save_fig(fig, out_dir / "sweep_top1_vs_ratio.png", dpi))

    # --- 2. Top-1 drop from prune vs ratio ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for imp in importances:
        imp_runs = by_imp[imp]
        xs, ys = [], []
        for r in ratios:
            match = [x for x in imp_runs if x.ratio == r]
            if not match:
                continue
            ev = match[0].eval_block
            before = stage_top1(ev, "before_prune")
            after = stage_top1(ev, "after_prune_pre_finetune")
            if math.isnan(before) or math.isnan(after):
                continue
            xs.append(r)
            ys.append(before - after)
        if xs:
            ax.plot(xs, ys, marker="o", label=short_importance(imp))
    ax.set_xlabel("Prune ratio")
    ax.set_ylabel("top1 drop (pp)")
    ax.set_title(f"{study_name} — top-1 drop right after prune")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    saved.append(_save_fig(fig, out_dir / "sweep_top1_prune_drop_vs_ratio.png", dpi))

    # --- 3. Class drop summaries vs ratio ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for imp in importances:
        imp_runs = by_imp[imp]
        xs, mean_ys, max_ys = [], [], []
        for r in ratios:
            match = [x for x in imp_runs if x.ratio == r]
            if not match:
                continue
            ev = match[0].eval_block
            before = per_class_dict(ev, "before_prune")
            after = per_class_dict(ev, "after_prune_pre_finetune")
            drops = drop_for_classes(before, after, union_class_ids(before, after))
            summary = summarize_class_drops(drops)
            if math.isnan(summary["mean"]):
                continue
            xs.append(r)
            mean_ys.append(summary["mean"])
            max_ys.append(summary["max"])
        if xs:
            axes[0].plot(xs, mean_ys, marker="o", label=short_importance(imp))
            axes[1].plot(xs, max_ys, marker="o", label=short_importance(imp))
    axes[0].set_title("Mean per-class prune drop")
    axes[1].set_title("Worst-class prune drop")
    for ax in axes:
        ax.set_xlabel("Prune ratio")
        ax.set_ylabel("drop (pp)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{study_name} — per-class drop summaries", y=1.02)
    fig.tight_layout()
    saved.append(_save_fig(fig, out_dir / "sweep_class_drop_summary_vs_ratio.png", dpi))

    # --- 4. Heatmap: prune drop (class × ratio), one file per importance ---
    for imp, imp_runs in by_imp.items():
        matrix: list[list[float]] = []
        for c in classes:
            row: list[float] = []
            for r in ratios:
                match = [x for x in imp_runs if x.ratio == r]
                if not match:
                    row.append(MISSING)
                    continue
                run = match[0]
                if run.data.get("per_class_drop"):
                    row.append(stored_per_class_drop(run, "after_prune_vs_initial", c))
                else:
                    ev = run.eval_block
                    before = per_class_dict(ev, "before_prune")
                    after = per_class_dict(ev, "after_prune_pre_finetune")
                    drops = drop_for_classes(before, after, [c])
                    row.append(drops[0])
            matrix.append(row)
        label = short_importance(imp)
        path = plot_matrix_heatmap(
            matrix,
            row_labels=classes,
            col_labels=ratio_cols,
            title=f"{study_name} — prune drop per class ({label})",
            cbar_label="drop (pp)",
            out_path=out_dir / f"sweep_prune_drop_heatmap_{label}.png",
            dpi=dpi,
            cmap="Reds",
            diverging=False,
        )
        saved.append(path)

    # --- 5. Heatmap: after finetune accuracy (reference absolutes) ---
    for imp, imp_runs in by_imp.items():
        matrix = []
        for c in classes:
            row = []
            for r in ratios:
                match = [x for x in imp_runs if x.ratio == r]
                if not match:
                    row.append(MISSING)
                    continue
                after = per_class_dict(match[0].eval_block, "after_finetune")
                row.append(after[c] if c in after else MISSING)
            matrix.append(row)
        label = short_importance(imp)
        path = plot_matrix_heatmap(
            matrix,
            row_labels=classes,
            col_labels=ratio_cols,
            title=f"{study_name} — per-class acc after finetune ({label})",
            cbar_label="accuracy (%)",
            out_path=out_dir / f"sweep_after_ft_acc_heatmap_{label}.png",
            dpi=dpi,
            cmap="RdYlGn",
            vmin=0,
            vmax=100,
        )
        saved.append(path)

    # --- 6. Heatmap: remaining drop after finetune (before − after finetune) ---
    for imp, imp_runs in by_imp.items():
        matrix = []
        for c in classes:
            row = []
            for r in ratios:
                match = [x for x in imp_runs if x.ratio == r]
                if not match:
                    row.append(MISSING)
                    continue
                run = match[0]
                if run.data.get("per_class_drop"):
                    row.append(stored_per_class_drop(run, "after_finetune_vs_initial", c))
                else:
                    ev = run.eval_block
                    before = per_class_dict(ev, "before_prune")
                    after = per_class_dict(ev, "after_finetune")
                    drops = drop_for_classes(before, after, [c])
                    row.append(drops[0])
            matrix.append(row)
        label = short_importance(imp)
        path = plot_matrix_heatmap(
            matrix,
            row_labels=classes,
            col_labels=ratio_cols,
            title=f"{study_name} — per-class drop after finetune ({label})",
            cbar_label="drop (pp)",
            out_path=out_dir / f"sweep_post_ft_drop_heatmap_{label}.png",
            dpi=dpi,
            cmap="Reds",
            diverging=False,
        )
        saved.append(path)

    # --- 7. Heatmap: net change before prune → after finetune (signed Δ) ---
    for imp, imp_runs in by_imp.items():
        matrix = []
        for c in classes:
            row = []
            for r in ratios:
                match = [x for x in imp_runs if x.ratio == r]
                if not match:
                    row.append(MISSING)
                    continue
                ev = match[0].eval_block
                before = per_class_dict(ev, "before_prune")
                after = per_class_dict(ev, "after_finetune")
                if c in before and c in after:
                    row.append(after[c] - before[c])
                else:
                    row.append(MISSING)
            matrix.append(row)
        label = short_importance(imp)
        path = plot_matrix_heatmap(
            matrix,
            row_labels=classes,
            col_labels=ratio_cols,
            title=f"{study_name} — net Δ per class after finetune ({label})",
            cbar_label="Δ accuracy (pp)",
            out_path=out_dir / f"sweep_net_delta_heatmap_{label}.png",
            dpi=dpi,
            cmap="RdYlGn",
            diverging=True,
        )
        saved.append(path)

    # --- 8. Reference importance difference (prune drop) ---
    ref = reference_importance or importances[0]
    ref_runs = by_imp.get(ref, [])
    others = [i for i in importances if i != ref]
    for imp in others:
        imp_runs = by_imp[imp]
        matrix = []
        for c in classes:
            row = []
            for r in ratios:
                ref_match = [x for x in ref_runs if x.ratio == r]
                imp_match = [x for x in imp_runs if x.ratio == r]
                if not ref_match or not imp_match:
                    row.append(MISSING)
                    continue
                def prune_drop(ev: dict) -> dict[str, float]:
                    b = per_class_dict(ev, "before_prune")
                    a = per_class_dict(ev, "after_prune_pre_finetune")
                    return {c: drop_for_classes(b, a, [c])[0] for c in [c] if c in b and c in a}

                d_ref = prune_drop(ref_match[0].eval_block).get(c, MISSING)
                d_imp = prune_drop(imp_match[0].eval_block).get(c, MISSING)
                if math.isnan(d_ref) or math.isnan(d_imp):
                    row.append(MISSING)
                else:
                    row.append(d_imp - d_ref)
            matrix.append(row)
        label = short_importance(imp)
        ref_label = short_importance(ref)
        path = plot_matrix_heatmap(
            matrix,
            row_labels=classes,
            col_labels=ratio_cols,
            title=f"{study_name} — extra prune drop vs {ref_label} ({label})",
            cbar_label="Δ drop (pp)",
            out_path=out_dir / f"sweep_prune_drop_diff_{label}_vs_{ref_label}.png",
            dpi=dpi,
            diverging=True,
        )
        saved.append(path)

    # --- 9. Finetune top-1 vs epoch (all runs) ---
    fig, ax = plt.subplots(figsize=(9, 4.5))
    any_epoch = False
    for run in runs:
        epochs, scores = finetune_top1_history(run)
        valid = [(e, s) for e, s in zip(epochs, scores) if not math.isnan(s)]
        if not valid:
            continue
        any_epoch = True
        es, ss = zip(*valid)
        ax.plot(
            es,
            ss,
            label=f"{short_importance(run.importance)} @ {ratio_label(run.ratio)}",
            alpha=0.8,
        )
    if any_epoch:
        ax.set_xlabel("epoch")
        ax.set_ylabel("val top1")
        ax.set_title(f"{study_name} — finetune recovery")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2, loc="best")
        fig.tight_layout()
        saved.append(_save_fig(fig, out_dir / "sweep_top1_vs_epoch.png", dpi))
    else:
        plt.close(fig)

    # --- 10. CSV summary ---
    csv_path = out_dir / "sweep_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "stem",
                "importance",
                "ratio",
                "top1_before",
                "top1_after_prune",
                "top1_after_ft",
                "top1_prune_drop",
                "top1_net_delta",
                "mean_class_prune_drop",
                "max_class_prune_drop",
            ]
        )
        for run in runs:
            ev = run.eval_block
            b = stage_top1(ev, "before_prune")
            ap = stage_top1(ev, "after_prune_pre_finetune")
            aft = stage_top1(ev, "after_finetune")
            before_pc = per_class_dict(ev, "before_prune")
            after_pc = per_class_dict(ev, "after_prune_pre_finetune")
            drops = drop_for_classes(before_pc, after_pc, union_class_ids(before_pc, after_pc))
            summary = summarize_class_drops(drops)
            writer.writerow(
                [
                    run.stem,
                    run.importance,
                    run.ratio,
                    b,
                    ap,
                    aft,
                    (b - ap) if not (math.isnan(b) or math.isnan(ap)) else "",
                    (aft - b) if not (math.isnan(aft) or math.isnan(b)) else "",
                    summary["mean"],
                    summary["max"],
                ]
            )
    saved.append(csv_path)

    return saved


def plot_sweep_study(
    paths: list[str | Path],
    *,
    out_dir: str | Path,
    study_name: str = "sweep",
    reference_importance: str | None = None,
    dpi: int = 120,
) -> list[Path]:
    """
    Multi-file sweep and/or multi-round JSON files (via ``collect_sweep_runs``).
    """
    runs = collect_sweep_runs(paths)
    return plot_sweep_runs(
        runs,
        out_dir=out_dir,
        study_name=study_name,
        reference_importance=reference_importance,
        dpi=dpi,
    )
