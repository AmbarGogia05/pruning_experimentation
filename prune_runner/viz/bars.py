from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prune_runner.viz.metrics import MISSING, drop_for_classes, union_class_ids


def plot_horizontal_drops(
    *,
    classes: list[str],
    prune_drop: list[float] | None,
    post_ft_drop: list[float] | None,
    title: str,
    out_path: Path,
    dpi: int = 120,
    top_n: int | None = None,
) -> Path:
    """Sorted horizontal bars: prune drop (left) and remaining drop after finetune (right)."""
    n = len(classes)
    if n == 0:
        raise ValueError("no classes to plot")

    # Sort by prune drop (largest harm first); NaN sorts last
    def sort_key(i: int) -> float:
        if prune_drop and not math.isnan(prune_drop[i]):
            return -prune_drop[i]
        if post_ft_drop and not math.isnan(post_ft_drop[i]):
            return -post_ft_drop[i]
        return float("inf")

    order = sorted(range(n), key=sort_key)
    if top_n is not None:
        order = order[:top_n]

    labels = [classes[i] for i in order]
    fig_h = max(5, len(labels) * 0.22)
    fig, axes = plt.subplots(1, 2, figsize=(11, fig_h), sharey=True)

    def _barh(ax: plt.Axes, values: list[float] | None, color: str, xlabel: str) -> None:
        if values is None:
            ax.set_title(f"{xlabel}\n(no data)")
            ax.axis("off")
            return
        ys = np.arange(len(labels))
        vals = [values[i] if not math.isnan(values[i]) else np.nan for i in order]
        bars = ax.barh(ys, vals, color=color, height=0.7)
        for b, v in zip(bars, vals):
            if math.isnan(v):
                b.set_visible(False)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("drop (pp)")
        ax.set_title(xlabel)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.grid(axis="x", alpha=0.3)
        ax.invert_yaxis()

    _barh(axes[0], prune_drop, "#dd8452", "After prune (before finetune)")
    _barh(axes[1], post_ft_drop, "#c44e52", "After finetune (still vs before prune)")
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
