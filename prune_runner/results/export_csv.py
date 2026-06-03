from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prune_runner.config import load_config
from prune_runner.viz.metrics import to_percent_accuracy

_PRIMARY_KEYS = ("top1", "mAP", "mAP_50", "mAP50")

# Excel styling (openpyxl)
_COLOR_TITLE_BG = "1F3864"
_COLOR_TITLE_FG = "FFFFFF"
_COLOR_SECTION_BG = "D6E4F0"
_COLOR_SECTION_FG = "1F3864"
_COLOR_META_LABEL = "F2F2F2"
_COLOR_HEADER_SUMMARY = "4472C4"
_COLOR_HEADER_STATIC = "5B9BD5"
_COLOR_HEADER_PRE = "ED7D31"
_COLOR_HEADER_POST = "70AD47"
_COLOR_ROW_ALT = "F8FAFC"
_COLOR_ROW_EVEN = "FFFFFF"
_COLOR_BORDER = "B4C6E7"


def _round_pct(val: Any) -> float | str:
    if val is None or val == "":
        return ""
    if isinstance(val, (int, float)):
        return round(float(val), 2)
    return val


def _is_percent_column(name: str) -> bool:
    n = name.lower()
    return (
        "%" in name
        or "(pp)" in name
        or "top-1" in n
        or "accuracy" in n
        or "drop" in n
    )


def _format_row_values(row: dict[str, Any], fieldnames: list[str]) -> list[Any]:
    return [_round_pct(row.get(f, "")) if _is_percent_column(f) else row.get(f, "") for f in fieldnames]


@dataclass
class ReportTables:
    """Structured tables for a single export file."""

    meta_lines: list[tuple[str, str]] = field(default_factory=list)
    top1_after_finetune: list[dict[str, Any]] = field(default_factory=list)
    top1_all_stages: list[dict[str, Any]] = field(default_factory=list)
    compute: list[dict[str, Any]] = field(default_factory=list)
    top1_drops: list[dict[str, Any]] = field(default_factory=list)
    per_class_wide: list[dict[str, Any]] = field(default_factory=list)
    per_class_wide_columns: list[str] = field(default_factory=list)


def _eval_top1(metrics: dict[str, Any] | None) -> float | None:
    if not metrics:
        return None
    for key in _PRIMARY_KEYS:
        if key in metrics and isinstance(metrics[key], (int, float)):
            return float(metrics[key])
    return None


def _rounds_sorted(data: dict[str, Any]) -> list[dict[str, Any]]:
    rounds = data.get("rounds") or []
    if rounds:
        return sorted(rounds, key=lambda r: int(r.get("round", 0)))
    ev = data.get("eval") or {}
    if not ev.get("after_prune_pre_finetune") and not ev.get("after_finetune"):
        return []
    pruning = data.get("pruning") or {}
    return [
        {
            "round": 0,
            "cumulative_pruning_ratio": float(pruning.get("ratio", 0.0)),
            "eval": {
                "before_prune": ev.get("before_prune"),
                "at_round_start": ev.get("before_prune"),
                "after_prune_pre_finetune": ev.get("after_prune_pre_finetune"),
                "after_finetune": ev.get("after_finetune"),
            },
            "model": {
                "after_finetune": data.get("compute", {}).get("after_prune"),
            },
            "metrics": _legacy_metrics(ev),
            "per_class_drop": {},
        }
    ]


def _legacy_metrics(ev: dict[str, Any]) -> dict[str, Any]:
    initial = ev.get("before_prune") or {}
    ap = ev.get("after_prune_pre_finetune") or {}
    aft = ev.get("after_finetune") or ap
    return {
        "top1": {
            "at_round_start": _eval_top1(initial),
            "after_prune": _eval_top1(ap),
            "after_finetune": _eval_top1(aft),
        }
    }


def _per_class_from_eval(eval_dict: dict[str, Any] | None) -> dict[str, float]:
    if not eval_dict:
        return {}
    return to_percent_accuracy(
        {str(k): float(v) for k, v in (eval_dict.get("per_class") or {}).items()}
    )


def _model_snapshot(row: dict[str, Any], key: str) -> dict[str, Any]:
    model = row.get("model") or {}
    snap = model.get(key) or {}
    if snap:
        return snap
    if key == "after_prune":
        return {
            "params": row.get("params_after_prune"),
            "flops": (row.get("compute_after_prune") or {}).get("flops"),
            "param_fraction_removed_vs_initial": None,
            "flops_fraction_vs_initial": None,
        }
    return {
        "params": row.get("params_after_finetune"),
        "flops": (row.get("compute_after_finetune") or {}).get("flops"),
        "param_fraction_removed_vs_initial": snap.get("param_fraction_removed_vs_initial"),
        "flops_fraction_vs_initial": snap.get("flops_fraction_vs_initial"),
    }


def imagefolder_class_counts(cfg_path: str | Path) -> dict[str, dict[str, Any]]:
    cfg = load_config(cfg_path)
    data = cfg.section("data")
    if str(data.get("plugin", "")) != "data_plugins.imagefolder":
        return {}

    root = Path(data["root"]).expanduser().resolve()
    train_dir = root / str(data.get("train_dir", "train"))
    val_dir = root / str(data.get("val_dir", "val"))
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

    def count_dir(base: Path) -> dict[str, int]:
        counts: dict[str, int] = {}
        if not base.is_dir():
            return counts
        for class_dir in sorted(base.iterdir()):
            if not class_dir.is_dir():
                continue
            n = sum(1 for f in class_dir.iterdir() if f.suffix.lower() in exts)
            counts[class_dir.name] = n
        return counts

    train_counts = count_dir(train_dir)
    val_counts = count_dir(val_dir)
    out: dict[str, dict[str, Any]] = {}
    try:
        from torchvision import datasets

        train_ds = datasets.ImageFolder(train_dir, transform=None)
        for idx, name in enumerate(train_ds.classes):
            out[str(idx)] = {
                "class_name": name,
                "train_samples": train_counts.get(name, 0),
                "val_samples": val_counts.get(name, 0),
            }
    except Exception:
        for name in sorted(set(train_counts) | set(val_counts)):
            out[name] = {
                "class_name": name,
                "train_samples": train_counts.get(name, 0),
                "val_samples": val_counts.get(name, 0),
            }
    return out


def _fmt_millions(n: Any) -> float | None:
    if n is None:
        return None
    return round(float(n) / 1e6, 4)


def _fmt_gflops(flops: Any) -> float | None:
    if flops is None:
        return None
    return round(float(flops) / 1e9, 4)


def _mean_drop(drop_map: dict[str, float] | None) -> float | None:
    if not drop_map:
        return None
    vals = [float(v) for v in drop_map.values()]
    return _round_pct(sum(vals) / len(vals)) if vals else None


def _per_class_round_label(row: dict[str, Any]) -> str:
    ri = int(row.get("round", 0))
    cum_pct = round(float(row.get("cumulative_pruning_ratio", 0)) * 100, 2)
    return f"Round {ri} ({cum_pct}% target)"


def _round_label(row: dict[str, Any]) -> str:
    ri = int(row.get("round", 0))
    cum = float(row.get("cumulative_pruning_ratio", 0))
    return f"Round {ri} ({cum * 100:.0f}% cumulative prune target)"


def build_report_tables(
    results_path: str | Path,
    *,
    config_path: str | Path | None = None,
) -> ReportTables:
    results_path = Path(results_path).expanduser().resolve()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    meta = data.get("metadata") or {}
    pruning = data.get("pruning") or {}
    cfg_path = Path(config_path or meta.get("config_path") or "")
    rounds = _rounds_sorted(data)
    eval_initial = (data.get("eval") or {}).get("before_prune") or {}
    initial_pc = _per_class_from_eval(eval_initial)
    initial_top1 = _eval_top1(eval_initial)

    compute_before = (data.get("compute") or {}).get("before_prune") or {}
    params_before = (data.get("model") or {}).get("params_before") or compute_before.get("params")
    flops_before = compute_before.get("flops")
    class_info = imagefolder_class_counts(cfg_path) if cfg_path.exists() else {}

    report = ReportTables()
    report.meta_lines = [
        ("Experiment", meta.get("stem", results_path.stem)),
        ("Results file", str(results_path)),
        ("Config", str(cfg_path) if cfg_path else ""),
        ("Task", str(meta.get("task", ""))),
        ("Pruning importance", str(pruning.get("importance", ""))),
        ("Total prune ratio (target)", str(pruning.get("ratio", ""))),
        ("Prune rounds", str(len(rounds) or pruning.get("rounds", ""))),
        ("Saved at (UTC)", str(meta.get("saved_at", ""))),
        ("Status", str(meta.get("status", "complete"))),
    ]

    report.top1_after_finetune.append(
        {
            "Stage": "Baseline (before any pruning)",
            "Round index": "",
            "Cumulative prune target (%)": 0,
            "Top-1 accuracy (%)": _round_pct(initial_top1),
        }
    )
    for row in rounds:
        m = row.get("metrics") or {}
        top1 = (m.get("top1") or {}).get("after_finetune")
        if top1 is None:
            top1 = _eval_top1((row.get("eval") or {}).get("after_finetune"))
        report.top1_after_finetune.append(
            {
                "Stage": _round_label(row),
                "Round index": int(row.get("round", 0)),
                "Cumulative prune target (%)": _round_pct(
                    float(row.get("cumulative_pruning_ratio", 0)) * 100
                ),
                "Top-1 accuracy (%)": _round_pct(top1),
            }
        )

    report.top1_all_stages.append(
        {
            "Stage": "Baseline",
            "Round index": "",
            "Cumulative prune target (%)": 0,
            "Top-1 at round start (%)": _round_pct(initial_top1),
            "Top-1 after prune (%)": "",
            "Top-1 after finetune (%)": _round_pct(initial_top1),
        }
    )
    for row in rounds:
        m = row.get("metrics") or {}
        t = m.get("top1") or {}
        ev = row.get("eval") or {}
        report.top1_all_stages.append(
            {
                "Stage": _round_label(row),
                "Round index": int(row.get("round", 0)),
                "Cumulative prune target (%)": _round_pct(
                    float(row.get("cumulative_pruning_ratio", 0)) * 100
                ),
                "Top-1 at round start (%)": _round_pct(
                    t.get("at_round_start") or _eval_top1(ev.get("at_round_start"))
                ),
                "Top-1 after prune (%)": _round_pct(
                    t.get("after_prune") or _eval_top1(ev.get("after_prune_pre_finetune"))
                ),
                "Top-1 after finetune (%)": _round_pct(
                    t.get("after_finetune") or _eval_top1(ev.get("after_finetune"))
                ),
            }
        )

    report.compute.append(
        {
            "Stage": "Baseline (before pruning)",
            "Round index": "",
            "Cumulative prune target (%)": 0,
            "Parameters (millions)": _fmt_millions(params_before),
            "FLOPs (GFLOPs)": _fmt_gflops(flops_before),
            "% params removed vs baseline": _round_pct(0),
            "% FLOPs vs baseline": _round_pct(100),
        }
    )
    for row in rounds:
        snap = _model_snapshot(row, "after_finetune") or _model_snapshot(row, "after_prune")
        pf = snap.get("param_fraction_removed_vs_initial")
        ff = snap.get("flops_fraction_vs_initial")
        report.compute.append(
            {
                "Stage": _round_label(row),
                "Round index": int(row.get("round", 0)),
                "Cumulative prune target (%)": _round_pct(
                    float(row.get("cumulative_pruning_ratio", 0)) * 100
                ),
                "Parameters (millions)": _fmt_millions(snap.get("params")),
                "FLOPs (GFLOPs)": _fmt_gflops(snap.get("flops")),
                "% params removed vs baseline": _round_pct(pf * 100) if pf is not None else "",
                "% FLOPs vs baseline": _round_pct(ff * 100) if ff is not None else "",
            }
        )

    for row in rounds:
        m = row.get("metrics") or {}
        td = m.get("top1_drop") or {}
        report.top1_drops.append(
            {
                "Stage": _round_label(row),
                "Round index": int(row.get("round", 0)),
                "Cumulative prune target (%)": _round_pct(
                    float(row.get("cumulative_pruning_ratio", 0)) * 100
                ),
                "Top-1 drop after prune vs baseline (pp)": _round_pct(
                    td.get("after_prune_vs_initial")
                ),
                "Top-1 drop after finetune vs baseline (pp)": _round_pct(
                    td.get("after_finetune_vs_initial")
                ),
                "Mean per-class drop after prune (pp)": _mean_drop(
                    (row.get("per_class_drop") or {}).get("after_prune_vs_initial")
                ),
                "Mean per-class drop after finetune (pp)": _mean_drop(
                    (row.get("per_class_drop") or {}).get("after_finetune_vs_initial")
                ),
            }
        )

    static_cols = [
        "Class ID",
        "Class name",
        "Train images",
        "Val images",
        "Initial accuracy — before prune (%)",
    ]
    pre_cols: list[str] = []
    post_cols: list[str] = []
    for row in rounds:
        label = _per_class_round_label(row)
        pre_cols.append(f"{label} — at round start (%)")
        pre_cols.append(f"{label} — after prune (%)")
    for row in rounds:
        label = _per_class_round_label(row)
        post_cols.append(f"{label} — after finetune (%)")
    report.per_class_wide_columns = static_cols + pre_cols + post_cols

    all_class_ids = sorted(
        set(initial_pc.keys())
        | {
            c
            for row in rounds
            for block in (row.get("eval") or {}).values()
            if isinstance(block, dict)
            for c in (block.get("per_class") or {})
        },
        key=lambda x: int(x) if str(x).isdigit() else str(x),
    )
    for cid in all_class_ids:
        info = class_info.get(cid, {})
        w: dict[str, Any] = {
            "Class ID": cid,
            "Class name": info.get("class_name", ""),
            "Train images": info.get("train_samples", ""),
            "Val images": info.get("val_samples", ""),
            "Initial accuracy — before prune (%)": _round_pct(initial_pc.get(cid)),
        }
        for row in rounds:
            label = _per_class_round_label(row)
            ev = row.get("eval") or {}
            w[f"{label} — at round start (%)"] = _round_pct(
                _per_class_from_eval(ev.get("at_round_start")).get(cid)
            )
            w[f"{label} — after prune (%)"] = _round_pct(
                _per_class_from_eval(ev.get("after_prune_pre_finetune")).get(cid)
            )
        for row in rounds:
            label = _per_class_round_label(row)
            ev = row.get("eval") or {}
            w[f"{label} — after finetune (%)"] = _round_pct(
                _per_class_from_eval(ev.get("after_finetune")).get(cid)
            )
        report.per_class_wide.append(w)

    return report


def _write_section_csv(
    writer: csv.writer,
    title: str,
    description: str,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> None:
    writer.writerow([])
    writer.writerow([title])
    writer.writerow([description])
    writer.writerow(fieldnames)
    for row in rows:
        writer.writerow(_format_row_values(row, fieldnames))


def export_results_csv(
    results_path: str | Path,
    *,
    out_path: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    """Write one UTF-8 CSV with labelled sections (Excel-friendly)."""
    out_path = Path(out_path)
    report = build_report_tables(results_path, config_path=config_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["PRUNING EXPERIMENT RESULTS REPORT"])
        w.writerow(["Generated from pruning_experimentation/export_results.py"])
        w.writerow([])
        w.writerow(["Experiment metadata"])
        w.writerow(["Field", "Value"])
        for k, v in report.meta_lines:
            w.writerow([k, v])

        if report.top1_after_finetune:
            cols = list(report.top1_after_finetune[0].keys())
            _write_section_csv(
                w,
                "TABLE 1 — Top-1 accuracy after finetune (headline metric)",
                "Validation top-1 (%) after each round's finetune stage. Higher is better.",
                cols,
                report.top1_after_finetune,
            )

        if report.compute:
            cols = list(report.compute[0].keys())
            _write_section_csv(
                w,
                "TABLE 2 — Model size and compute cost",
                "Parameters in millions and FLOPs in GFLOPs after each round (post-finetune snapshot).",
                cols,
                report.compute,
            )

        if report.top1_all_stages:
            cols = list(report.top1_all_stages[0].keys())
            _write_section_csv(
                w,
                "TABLE 3 — Top-1 accuracy through each round (all stages)",
                "Compare damage right after prune vs recovery after finetune.",
                cols,
                report.top1_all_stages,
            )

        if report.top1_drops:
            cols = list(report.top1_drops[0].keys())
            _write_section_csv(
                w,
                "TABLE 4 — Accuracy drop vs baseline",
                "Positive values mean accuracy lost versus the initial model (percentage points).",
                cols,
                report.top1_drops,
            )

        if report.per_class_wide:
            _write_section_csv(
                w,
                "TABLE 5 — Per-class validation accuracy (%)",
                "One row per class; includes dataset train/val image counts when config is available.",
                report.per_class_wide_columns,
                report.per_class_wide,
            )

    return out_path


def _xlsx_styles():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    thin = Side(style="thin", color=_COLOR_BORDER)
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    wrap = Alignment(wrap_text=True, vertical="center")
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    return {
        "border": border,
        "wrap": wrap,
        "center": center,
        "title_font": Font(bold=True, size=16, color=_COLOR_TITLE_FG),
        "subtitle_font": Font(size=11, color="D9E2F3"),
        "section_font": Font(bold=True, size=12, color=_COLOR_SECTION_FG),
        "section_fill": PatternFill("solid", fgColor=_COLOR_SECTION_BG),
        "meta_label_fill": PatternFill("solid", fgColor=_COLOR_META_LABEL),
        "header_font": Font(bold=True, color="FFFFFF", size=10),
        "header_summary": PatternFill("solid", fgColor=_COLOR_HEADER_SUMMARY),
        "header_static": PatternFill("solid", fgColor=_COLOR_HEADER_STATIC),
        "header_pre": PatternFill("solid", fgColor=_COLOR_HEADER_PRE),
        "header_post": PatternFill("solid", fgColor=_COLOR_HEADER_POST),
        "row_alt": PatternFill("solid", fgColor=_COLOR_ROW_ALT),
        "row_even": PatternFill("solid", fgColor=_COLOR_ROW_EVEN),
        "pct_format": "0.00",
        "int_format": "#,##0",
    }


def _apply_cell_style(cell, *, styles: dict, fill=None, font=None, align=None, fmt=None) -> None:
    cell.border = styles["border"]
    if fill is not None:
        cell.fill = fill
    if font is not None:
        cell.font = font
    if align is not None:
        cell.alignment = align
    if fmt is not None and isinstance(cell.value, (int, float)):
        cell.number_format = fmt


def _header_fill_for_column(col_name: str, static_cols: list[str], pre_cols: list[str]) -> str:
    if col_name in static_cols:
        return "header_static"
    if col_name in pre_cols:
        return "header_pre"
    return "header_post"


def export_results_xlsx(
    results_path: str | Path,
    *,
    out_path: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    """Write one Excel workbook with formatted summary + per-class sheets."""
    from openpyxl import Workbook
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    out_path = Path(out_path)
    report = build_report_tables(results_path, config_path=config_path)
    wb = Workbook()
    styles = _xlsx_styles()

    static_cols = report.per_class_wide_columns[:5] if report.per_class_wide_columns else []
    pre_cols = [
        c
        for c in report.per_class_wide_columns
        if "after finetune" not in c and c not in static_cols
    ]
    post_cols = [c for c in report.per_class_wide_columns if "after finetune" in c]

    def write_section_banner(ws, row: int, title: str, ncols: int) -> int:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=max(ncols, 2))
        cell = ws.cell(row, 1, title)
        cell.font = styles["section_font"]
        cell.fill = styles["section_fill"]
        cell.alignment = styles["wrap"]
        _apply_cell_style(cell, styles=styles)
        return row + 1

    def write_table(
        ws,
        start_row: int,
        section_title: str,
        section_desc: str,
        rows: list[dict[str, Any]],
        *,
        header_key: str = "header_summary",
    ) -> int:
        if not rows:
            return start_row
        cols = list(rows[0].keys())
        r = write_section_banner(ws, start_row, section_title, len(cols))
        if section_desc:
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=len(cols))
            desc_cell = ws.cell(r, 1, section_desc)
            desc_cell.alignment = styles["wrap"]
            _apply_cell_style(desc_cell, styles=styles)
            r += 1
        header_fill = styles[header_key]
        for c, name in enumerate(cols, start=1):
            cell = ws.cell(r, c, name)
            cell.font = styles["header_font"]
            cell.fill = header_fill
            cell.alignment = styles["center"]
            _apply_cell_style(cell, styles=styles, fill=header_fill, font=styles["header_font"])
        r += 1
        for i, row in enumerate(rows):
            row_fill = styles["row_alt"] if i % 2 else styles["row_even"]
            values = _format_row_values(row, cols)
            for c, (name, val) in enumerate(zip(cols, values), start=1):
                cell = ws.cell(r, c, val)
                cell.fill = row_fill
                fmt = styles["pct_format"] if _is_percent_column(name) else None
                if name in ("Train images", "Val images", "Round index") and isinstance(
                    val, (int, float)
                ):
                    fmt = styles["int_format"]
                _apply_cell_style(
                    cell,
                    styles=styles,
                    fill=row_fill,
                    align=styles["center"] if c > 1 else styles["wrap"],
                    fmt=fmt,
                )
            r += 1
        return r + 2

    def write_meta_table(ws, start_row: int) -> int:
        r = write_section_banner(ws, start_row, "Run metadata", 2)
        for i, (k, v) in enumerate(report.meta_lines):
            label = ws.cell(r, 1, k)
            value = ws.cell(r, 2, v)
            row_fill = styles["row_alt"] if i % 2 else styles["row_even"]
            label.font = Font(bold=True, size=10)
            _apply_cell_style(label, styles=styles, fill=styles["meta_label_fill"])
            _apply_cell_style(value, styles=styles, fill=row_fill, align=styles["wrap"])
            r += 1
        return r + 2

    # --- Sheet 1: Summary ---
    ws = wb.active
    ws.title = "Summary"
    ws.sheet_view.showGridLines = False
    exp_name = report.meta_lines[0][1] if report.meta_lines else ""
    ws.merge_cells("A1:H1")
    t1 = ws["A1"]
    t1.value = "Pruning experiment results"
    t1.font = styles["title_font"]
    t1.fill = PatternFill("solid", fgColor=_COLOR_TITLE_BG)
    t1.alignment = styles["wrap"]

    ws.merge_cells("A2:H2")
    t2 = ws["A2"]
    t2.value = exp_name
    t2.font = styles["subtitle_font"]
    t2.fill = PatternFill("solid", fgColor=_COLOR_TITLE_BG)
    t2.alignment = styles["wrap"]

    row = 4
    row = write_meta_table(ws, row)
    row = write_table(
        ws,
        row,
        "Top-1 accuracy after finetune (%)",
        "Headline result: validation top-1 after each round's finetune (2 decimal places).",
        report.top1_after_finetune,
    )
    row = write_table(
        ws,
        row,
        "Parameters (millions) and FLOPs (GFLOPs)",
        "Model cost after each round (post-finetune weights).",
        report.compute,
    )
    row = write_table(
        ws,
        row,
        "Top-1 at round start / after prune / after finetune (%)",
        "Full accuracy trajectory within each round — compare prune damage vs finetune recovery.",
        report.top1_all_stages,
    )
    write_table(
        ws,
        row,
        "Accuracy drop vs initial baseline (pp)",
        "Overall and mean per-class drop; positive values mean accuracy lost.",
        report.top1_drops,
    )
    for col in range(1, 12):
        ws.column_dimensions[get_column_letter(col)].width = 24

    # --- Sheet 2: Per-class ---
    ws2 = wb.create_sheet("Per-class accuracy")
    ws2.sheet_view.showGridLines = False
    ncols = max(len(report.per_class_wide_columns), 6)
    ws2.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    pc_title = ws2.cell(1, 1, "Per-class validation accuracy (%)")
    pc_title.font = styles["title_font"]
    pc_title.fill = PatternFill("solid", fgColor=_COLOR_TITLE_BG)
    pc_title.alignment = styles["wrap"]

    ws2.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncols)
    pc_sub = ws2.cell(
        2,
        1,
        "Columns grouped: identity & baseline, then all pre-finetune stages (round start + after prune), "
        "then all post-finetune (after finetune). Orange = pre-finetune, green = post-finetune.",
    )
    pc_sub.font = Font(size=10, color="404040")
    pc_sub.alignment = styles["wrap"]

    if report.per_class_wide:
        cols = report.per_class_wide_columns
        header_row = 4
        group_row = 5
        data_start = 6

        for c, name in enumerate(cols, start=1):
            key = _header_fill_for_column(name, static_cols, pre_cols)
            cell = ws2.cell(header_row, c, name)
            cell.font = styles["header_font"]
            cell.fill = styles[key]
            cell.alignment = styles["center"]
            _apply_cell_style(
                cell,
                styles=styles,
                fill=styles[key],
                font=styles["header_font"],
                align=styles["center"],
            )

        if pre_cols:
            ws2.merge_cells(
                start_row=group_row,
                start_column=len(static_cols) + 1,
                end_row=group_row,
                end_column=len(static_cols) + len(pre_cols),
            )
            pre_band = ws2.cell(group_row, len(static_cols) + 1, "Pre-finetune (at round start & after prune)")
            pre_band.font = Font(bold=True, color="FFFFFF", size=10)
            pre_band.fill = PatternFill("solid", fgColor=_COLOR_HEADER_PRE)
            pre_band.alignment = styles["center"]
        if post_cols:
            start_post = len(static_cols) + len(pre_cols) + 1
            ws2.merge_cells(
                start_row=group_row,
                start_column=start_post,
                end_row=group_row,
                end_column=start_post + len(post_cols) - 1,
            )
            post_band = ws2.cell(group_row, start_post, "Post-finetune (after finetune)")
            post_band.font = Font(bold=True, color="FFFFFF", size=10)
            post_band.fill = PatternFill("solid", fgColor=_COLOR_HEADER_POST)
            post_band.alignment = styles["center"]

        for i, row in enumerate(report.per_class_wide):
            excel_row = data_start + i
            row_fill = styles["row_alt"] if i % 2 else styles["row_even"]
            values = _format_row_values(row, cols)
            for c, (name, val) in enumerate(zip(cols, values), start=1):
                cell = ws2.cell(excel_row, c, val)
                cell.fill = row_fill
                fmt = styles["pct_format"] if _is_percent_column(name) else None
                if name in ("Train images", "Val images") and isinstance(val, (int, float)):
                    fmt = styles["int_format"]
                _apply_cell_style(
                    cell,
                    styles=styles,
                    fill=row_fill,
                    align=styles["center"] if _is_percent_column(name) else styles["wrap"],
                    fmt=fmt,
                )

        first_acc_col = len(static_cols) + 1
        last_col = len(cols)
        if last_col >= first_acc_col:
            col_letter_start = get_column_letter(first_acc_col)
            col_letter_end = get_column_letter(last_col)
            rng = (
                f"{col_letter_start}{data_start}:{col_letter_end}"
                f"{data_start + len(report.per_class_wide) - 1}"
            )
            ws2.conditional_formatting.add(
                rng,
                ColorScaleRule(
                    start_type="num",
                    start_value=0,
                    start_color="F8696B",
                    mid_type="num",
                    mid_value=50,
                    mid_color="FFEB84",
                    end_type="num",
                    end_value=100,
                    end_color="63BE7B",
                ),
            )

        ws2.freeze_panes = ws2.cell(data_start, len(static_cols) + 1)

    for col in range(1, min(len(report.per_class_wide_columns) + 1, 60)):
        letter = get_column_letter(col)
        width = 14 if col <= 4 else 20
        ws2.column_dimensions[letter].width = width

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


def export_results_report(
    results_path: str | Path,
    *,
    out_path: str | Path | None = None,
    config_path: str | Path | None = None,
    prefer_xlsx: bool = True,
) -> Path:
    """
    Export a single presentable report file (``.xlsx`` preferred, else ``.csv``).
    """
    results_path = Path(results_path).expanduser().resolve()
    stem = json.loads(results_path.read_text(encoding="utf-8")).get("metadata", {}).get(
        "stem", results_path.stem
    )
    if out_path is None:
        base = results_path.parent.parent / "tables"
        out_path = base / f"{stem}_report.xlsx" if prefer_xlsx else base / f"{stem}_report.csv"
    else:
        out_path = Path(out_path)

    if prefer_xlsx and out_path.suffix.lower() != ".csv":
        try:
            return export_results_xlsx(results_path, out_path=out_path, config_path=config_path)
        except ImportError:
            out_path = out_path.with_suffix(".csv")

    if out_path.suffix.lower() in (".xlsx", ".xls"):
        return export_results_xlsx(results_path, out_path=out_path, config_path=config_path)

    return export_results_csv(results_path, out_path=out_path, config_path=config_path)
