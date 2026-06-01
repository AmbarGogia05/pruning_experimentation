from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from prune_runner.viz.load import load_results, stem_from_results

STAGES = ("before_prune", "after_prune_pre_finetune", "after_finetune")
STAGE_LABELS = {
    "before_prune": "Before prune",
    "after_prune_pre_finetune": "After prune",
    "after_finetune": "After finetune",
}

PRIMARY_METRIC_KEYS = ("top1", "mAP", "mAP_50", "mAP50")


def _primary_metric(stage_metrics: dict[str, Any]) -> tuple[str, float] | None:
    if not stage_metrics:
        return None
    for key in PRIMARY_METRIC_KEYS:
        if key in stage_metrics and isinstance(stage_metrics[key], (int, float)):
            return key, float(stage_metrics[key])
    return None


def _stage_metrics(eval_block: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for stage in STAGES:
        block = eval_block.get(stage) or {}
        found = _primary_metric(block)
        out[stage] = found[1] if found else None
    return out


def _per_class_sorted(per_class: dict[str, Any]) -> tuple[list[str], list[float]]:
    classes = sorted(per_class.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
    return classes, [float(per_class[c]) for c in classes]


def _plot_per_class_before_after(
    eval_block: dict[str, Any],
    *,
    stem: str,
    out_dir: Path,
    dpi: int,
) -> Path | None:
    before = (eval_block.get("before_prune") or {}).get("per_class") or {}
    after = (eval_block.get("after_finetune") or {}).get("per_class") or {}
    if not before or not after:
        return None

    classes = sorted(set(before) | set(after), key=lambda x: int(x) if str(x).isdigit() else str(x))
    before_vals = [float(before.get(c, 0.0)) for c in classes]
    after_vals = [float(after.get(c, 0.0)) for c in classes]
    delta = [a - b for b, a in zip(before_vals, after_vals)]

    n = len(classes)
    fig_w = max(10, n * 0.22)
    fig, axes = plt.subplots(2, 1, figsize=(fig_w, 7), gridspec_kw={"height_ratios": [2, 1]})

    x = range(n)
    width = 0.38
    ax0 = axes[0]
    ax0.bar([i - width / 2 for i in x], before_vals, width=width, label="Before prune", color="#4c72b0")
    ax0.bar([i + width / 2 for i in x], after_vals, width=width, label="After finetune", color="#55a868")
    ax0.set_xticks(list(x))
    ax0.set_xticklabels(classes, rotation=90, fontsize=7)
    ax0.set_ylabel("accuracy (%)")
    ax0.set_title(f"{stem} — per-class: before prune vs after finetune")
    ax0.legend(fontsize=8, loc="upper right")
    ax0.grid(axis="y", alpha=0.3)

    ax1 = axes[1]
    colors = ["#55a868" if d >= 0 else "#c44e52" for d in delta]
    ax1.bar(list(x), delta, color=colors)
    ax1.axhline(0, color="black", linewidth=0.6)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(classes, rotation=90, fontsize=7)
    ax1.set_ylabel("Δ accuracy (pp)")
    ax1.set_title("After finetune minus before prune")
    ax1.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = out_dir / f"{stem}_per_class_before_after.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _history_series(finetune_block: dict[str, Any], section: str) -> tuple[list[int], list[float], list[float | None]]:
    history = (finetune_block.get(section) or {}).get("history") or []
    epochs: list[int] = []
    train_loss: list[float] = []
    val_primary: list[float | None] = []
    for row in history:
        epochs.append(int(row.get("epoch", len(epochs) + 1)))
        train_loss.append(float(row.get("train_loss", 0.0)))
        val_block = row.get("val") or {}
        found = _primary_metric(val_block)
        val_primary.append(found[1] if found else None)
    return epochs, train_loss, val_primary


def plot_experiment(
    results_path: str | Path,
    *,
    out_dir: str | Path,
    show_per_class: bool = False,
    dpi: int = 120,
) -> list[Path]:
    results_path = Path(results_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_results(results_path)
    stem = stem_from_results(data, results_path)
    saved: list[Path] = []

    # --- 1. Stage accuracy / primary metric ---
    eval_block = data.get("eval") or {}
    stage_vals = _stage_metrics(eval_block)
    if any(v is not None for v in stage_vals.values()):
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = [STAGE_LABELS[s] for s in STAGES]
        values = [stage_vals[s] if stage_vals[s] is not None else 0.0 for s in STAGES]
        colors = ["#4c72b0", "#dd8452", "#55a868"]
        ax.bar(labels, values, color=colors)
        metric_name = "metric"
        for s in STAGES:
            block = eval_block.get(s) or {}
            found = _primary_metric(block)
            if found:
                metric_name = found[0]
                break
        ax.set_ylabel(metric_name)
        ax.set_title(f"{stem} — eval by stage")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"{stem}_stages.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append(path)

    # --- 2. Training curves (pre_adapt + finetune) ---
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
            ax.plot(val_epochs, val_vals, label="val metric", color="#55a868")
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

    # --- 3. Params & FLOPs ---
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

    # --- 4. Per-class before prune vs after finetune (always when both stages logged) ---
    before_after = _plot_per_class_before_after(eval_block, stem=stem, out_dir=out_dir, dpi=dpi)
    if before_after:
        saved.append(before_after)

    # --- 5. Per-class after finetune only (optional) ---
    if show_per_class:
        after = eval_block.get("after_finetune") or {}
        per_class = after.get("per_class") or {}
        if per_class:
            classes, accs = _per_class_sorted(per_class)
            fig, ax = plt.subplots(figsize=(max(8, len(classes) * 0.15), 4))
            ax.bar(range(len(classes)), accs, color="#55a868")
            ax.set_xticks(range(len(classes)))
            ax.set_xticklabels(classes, rotation=90, fontsize=7)
            ax.set_ylabel("accuracy (%)")
            ax.set_title(f"{stem} — per-class (after finetune)")
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            path = out_dir / f"{stem}_per_class.png"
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
    metric_name = "metric"
    for rp in results_paths:
        data = load_results(rp)
        stem = stem_from_results(data, Path(rp))
        eval_block = data.get("eval") or {}
        stage_vals = _stage_metrics(eval_block)
        series.append((stem, stage_vals))
        for s in STAGES:
            block = eval_block.get(s) or {}
            found = _primary_metric(block)
            if found:
                metric_name = found[0]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(STAGES))
    width = 0.8 / max(len(series), 1)
    for i, (stem, stage_vals) in enumerate(series):
        offsets = [xi + (i - len(series) / 2) * width + width / 2 for xi in x]
        vals = [stage_vals[s] if stage_vals[s] is not None else 0.0 for s in STAGES]
        ax.bar(offsets, vals, width=width, label=stem)
    ax.set_xticks(list(x))
    ax.set_xticklabels([STAGE_LABELS[s] for s in STAGES])
    ax.set_ylabel(metric_name)
    ax.set_title("Experiment comparison")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
