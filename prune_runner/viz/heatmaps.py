from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.figure import Figure

from prune_runner.viz.metrics import MISSING


def _masked_matrix(rows: list[list[float]]) -> np.ma.MaskedArray:
    arr = np.array(rows, dtype=float)
    return np.ma.masked_invalid(arr)


def plot_matrix_heatmap(
    matrix: list[list[float]],
    *,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    cbar_label: str,
    out_path: Path,
    dpi: int = 120,
    cmap: str = "RdYlGn_r",
    diverging: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    figsize: tuple[float, float] | None = None,
) -> Path:
    data = _masked_matrix(matrix)
    n_rows, n_cols = data.shape
    if figsize is None:
        figsize = (max(4, n_cols * 1.1), max(4, n_rows * 0.22))

    fig: Figure
    fig, ax = plt.subplots(figsize=figsize)
    if diverging and (vmin is None or vmax is None):
        valid = data.compressed()
        if valid.size:
            lim = max(abs(float(valid.min())), abs(float(valid.max())), 1e-6)
            vmin, vmax = -lim, lim
        else:
            vmin, vmax = -1.0, 1.0

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="#d9d9d9")
    norm = colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax) if diverging else None
    im = ax.imshow(
        data,
        aspect="auto",
        cmap=cmap_obj,
        norm=norm,
        vmin=None if diverging else vmin,
        vmax=None if diverging else vmax,
    )
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def ratio_label(ratio: float) -> str:
    return f"{ratio * 100:.0f}%" if ratio <= 1 else f"{ratio:.2f}"
