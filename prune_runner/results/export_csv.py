from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prune_runner.config import load_config
from prune_runner.viz.metrics import to_percent_accuracy

_PRIMARY_KEYS = ("top1", "mAP", "mAP_50", "mAP50")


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
    return round(sum(vals) / len(vals), 4) if vals else None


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
            "Top-1 accuracy (%)": initial_top1,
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
                "Cumulative prune target (%)": round(
                    float(row.get("cumulative_pruning_ratio", 0)) * 100, 1
                ),
                "Top-1 accuracy (%)": top1,
            }
        )

    report.top1_all_stages.append(
        {
            "Stage": "Baseline",
            "Round index": "",
            "Cumulative prune target (%)": 0,
            "Top-1 at round start (%)": initial_top1,
            "Top-1 after prune (%)": "",
            "Top-1 after finetune (%)": initial_top1,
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
                "Cumulative prune target (%)": round(
                    float(row.get("cumulative_pruning_ratio", 0)) * 100, 1
                ),
                "Top-1 at round start (%)": t.get("at_round_start")
                or _eval_top1(ev.get("at_round_start")),
                "Top-1 after prune (%)": t.get("after_prune")
                or _eval_top1(ev.get("after_prune_pre_finetune")),
                "Top-1 after finetune (%)": t.get("after_finetune")
                or _eval_top1(ev.get("after_finetune")),
            }
        )

    report.compute.append(
        {
            "Stage": "Baseline (before pruning)",
            "Round index": "",
            "Cumulative prune target (%)": 0,
            "Parameters (millions)": _fmt_millions(params_before),
            "FLOPs (GFLOPs)": _fmt_gflops(flops_before),
            "% params removed vs baseline": 0,
            "% FLOPs vs baseline": 100,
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
                "Cumulative prune target (%)": round(
                    float(row.get("cumulative_pruning_ratio", 0)) * 100, 1
                ),
                "Parameters (millions)": _fmt_millions(snap.get("params")),
                "FLOPs (GFLOPs)": _fmt_gflops(snap.get("flops")),
                "% params removed vs baseline": round(pf * 100, 2) if pf is not None else "",
                "% FLOPs vs baseline": round(ff * 100, 2) if ff is not None else "",
            }
        )

    for row in rounds:
        m = row.get("metrics") or {}
        td = m.get("top1_drop") or {}
        report.top1_drops.append(
            {
                "Stage": _round_label(row),
                "Round index": int(row.get("round", 0)),
                "Cumulative prune target (%)": round(
                    float(row.get("cumulative_pruning_ratio", 0)) * 100, 1
                ),
                "Top-1 drop after prune vs baseline (pp)": td.get("after_prune_vs_initial"),
                "Top-1 drop after finetune vs baseline (pp)": td.get("after_finetune_vs_initial"),
                "Mean per-class drop after prune (pp)": _mean_drop(
                    (row.get("per_class_drop") or {}).get("after_prune_vs_initial")
                ),
                "Mean per-class drop after finetune (pp)": _mean_drop(
                    (row.get("per_class_drop") or {}).get("after_finetune_vs_initial")
                ),
            }
        )

    wide_cols = [
        "Class ID",
        "Class name",
        "Train images",
        "Val images",
        "Initial accuracy — before prune (%)",
    ]
    for row in rounds:
        ri = int(row.get("round", 0))
        cum_pct = int(float(row.get("cumulative_pruning_ratio", 0)) * 100)
        label = f"Round {ri} ({cum_pct}% target)"
        wide_cols.extend(
            [
                f"{label} — at round start (%)",
                f"{label} — after prune (%)",
                f"{label} — after finetune (%)",
            ]
        )
    report.per_class_wide_columns = wide_cols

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
            "Initial accuracy — before prune (%)": initial_pc.get(cid),
        }
        for row in rounds:
            ri = int(row.get("round", 0))
            cum_pct = int(float(row.get("cumulative_pruning_ratio", 0)) * 100)
            label = f"Round {ri} ({cum_pct}% target)"
            ev = row.get("eval") or {}
            w[f"{label} — at round start (%)"] = _per_class_from_eval(ev.get("at_round_start")).get(
                cid
            )
            w[f"{label} — after prune (%)"] = _per_class_from_eval(
                ev.get("after_prune_pre_finetune")
            ).get(cid)
            w[f"{label} — after finetune (%)"] = _per_class_from_eval(ev.get("after_finetune")).get(
                cid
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
        writer.writerow([row.get(f, "") for f in fieldnames])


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


def export_results_xlsx(
    results_path: str | Path,
    *,
    out_path: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    """Write one Excel workbook with formatted summary + per-class sheets."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    out_path = Path(out_path)
    report = build_report_tables(results_path, config_path=config_path)
    wb = Workbook()

    title_font = Font(bold=True, size=14)
    section_font = Font(bold=True, size=12, color="1F4E79")
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="4472C4")
    wrap = Alignment(wrap_text=True, vertical="top")

    def write_table(
        ws,
        start_row: int,
        section_title: str,
        section_desc: str,
        rows: list[dict[str, Any]],
    ) -> int:
        r = start_row
        ws.cell(r, 1, section_title).font = section_font
        r += 1
        ws.cell(r, 1, section_desc).alignment = wrap
        r += 1
        if not rows:
            return r + 1
        cols = list(rows[0].keys())
        for c, name in enumerate(cols, start=1):
            cell = ws.cell(r, c, name)
            cell.font = header_font
            cell.fill = header_fill
        r += 1
        for row in rows:
            for c, name in enumerate(cols, start=1):
                ws.cell(r, c, row.get(name, ""))
            r += 1
        return r + 2

    # --- Sheet 1: Summary ---
    ws = wb.active
    ws.title = "Summary"
    ws.cell(1, 1, "Pruning experiment results").font = title_font
    ws.cell(2, 1, report.meta_lines[0][1] if report.meta_lines else "")
    row = 4
    ws.cell(row, 1, "Run metadata").font = section_font
    row += 1
    for c, (k, v) in enumerate(report.meta_lines, start=1):
        ws.cell(row, 1, k)
        ws.cell(row, 2, v)
        row += 1
    row += 1

    row = write_table(
        ws,
        row,
        "Top-1 accuracy after finetune (%)",
        "Headline result: validation top-1 after each round's finetune.",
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
        "Full accuracy trajectory within each round.",
        report.top1_all_stages,
    )
    write_table(
        ws,
        row,
        "Accuracy drop vs initial baseline (pp)",
        "Overall and mean per-class drop; positive = accuracy lost.",
        report.top1_drops,
    )
    for col in range(1, 12):
        ws.column_dimensions[get_column_letter(col)].width = 22

    # --- Sheet 2: Per-class ---
    ws2 = wb.create_sheet("Per-class accuracy")
    ws2.cell(1, 1, "Per-class validation accuracy (%)").font = title_font
    ws2.cell(
        2,
        1,
        "Train/Val images from dataset folders when using data_plugins.imagefolder.",
    ).alignment = wrap
    write_table(
        ws2,
        4,
        "All classes",
        "",
        report.per_class_wide,
    )
    for col in range(1, min(len(report.per_class_wide_columns) + 1, 40)):
        ws2.column_dimensions[get_column_letter(col)].width = 18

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
