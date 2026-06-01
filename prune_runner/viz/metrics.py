from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prune_runner.viz.load import load_results, stem_from_results

STAGES = ("before_prune", "after_prune_pre_finetune", "after_finetune")
STAGE_LABELS = {
    "before_prune": "Before prune",
    "after_prune_pre_finetune": "After prune",
    "after_finetune": "After finetune",
}

PRIMARY_METRIC_KEYS = ("top1", "mAP", "mAP_50", "mAP50")
MISSING = float("nan")


@dataclass(frozen=True)
class RunRecord:
    path: Path
    data: dict[str, Any]
    stem: str
    importance: str
    ratio: float

    @property
    def importance_short(self) -> str:
        return short_importance(self.importance)

    @property
    def eval_block(self) -> dict[str, Any]:
        return self.data.get("eval") or {}


def short_importance(name: str) -> str:
    if not name:
        return "unknown"
    return name.split(".")[-1].replace("builtin_", "")


def primary_metric(stage_metrics: dict[str, Any]) -> tuple[str, float] | None:
    if not stage_metrics:
        return None
    for key in PRIMARY_METRIC_KEYS:
        if key in stage_metrics and isinstance(stage_metrics[key], (int, float)):
            return key, float(stage_metrics[key])
    return None


def stage_top1(eval_block: dict[str, Any], stage: str) -> float:
    block = eval_block.get(stage) or {}
    found = primary_metric(block)
    return found[1] if found else MISSING


def to_percent_accuracy(values: dict[str, float]) -> dict[str, float]:
    """Old results store per_class as 0–1; top1 is already 0–100."""
    if not values:
        return values
    if max(values.values()) <= 1.0:
        return {k: float(v) * 100.0 for k, v in values.items()}
    return {k: float(v) for k, v in values.items()}


def per_class_dict(eval_block: dict[str, Any], stage: str) -> dict[str, float]:
    block = eval_block.get(stage) or {}
    raw = block.get("per_class") or {}
    return to_percent_accuracy({str(k): float(v) for k, v in raw.items()})


def union_class_ids(*dicts: dict[str, float]) -> list[str]:
    keys: set[str] = set()
    for d in dicts:
        keys.update(d.keys())
    return sorted(keys, key=lambda x: int(x) if str(x).isdigit() else str(x))


def values_for_classes(per_class: dict[str, float], classes: list[str]) -> list[float]:
    return [per_class[c] if c in per_class else MISSING for c in classes]


def drop_for_classes(
    before: dict[str, float],
    after: dict[str, float],
    classes: list[str],
) -> list[float]:
    """Positive = accuracy lost (before - after). NaN if either stage missing for class."""
    out: list[float] = []
    for c in classes:
        if c in before and c in after:
            out.append(before[c] - after[c])
        else:
            out.append(MISSING)
    return out


def load_run(path: str | Path) -> RunRecord:
    path = Path(path).expanduser().resolve()
    data = load_results(path)
    pruning = data.get("pruning") or {}
    importance = str(pruning.get("importance") or "unknown")
    ratio = float(pruning.get("ratio", 0.0))
    return RunRecord(
        path=path,
        data=data,
        stem=stem_from_results(data, path),
        importance=importance,
        ratio=ratio,
    )


def load_runs(paths: list[str | Path]) -> list[RunRecord]:
    runs = [load_run(p) for p in paths]
    return sorted(runs, key=lambda r: (r.importance, r.ratio, r.stem))


def group_by_importance(runs: list[RunRecord]) -> dict[str, list[RunRecord]]:
    groups: dict[str, list[RunRecord]] = {}
    for run in runs:
        groups.setdefault(run.importance, []).append(run)
    for imp in groups:
        groups[imp] = sorted(groups[imp], key=lambda r: r.ratio)
    return groups


def unique_ratios(runs: list[RunRecord]) -> list[float]:
    return sorted({r.ratio for r in runs})


def unique_importances(runs: list[RunRecord]) -> list[str]:
    seen: list[str] = []
    for r in runs:
        if r.importance not in seen:
            seen.append(r.importance)
    return seen


def class_order_by_mean_drop(runs: list[RunRecord]) -> list[str]:
    """Classes sorted by mean prune-drop (desc); fragile classes first."""
    accum: dict[str, list[float]] = {}
    for run in runs:
        ev = run.eval_block
        before = per_class_dict(ev, "before_prune")
        after = per_class_dict(ev, "after_prune_pre_finetune")
        classes = union_class_ids(before, after)
        for c, d in zip(classes, drop_for_classes(before, after, classes)):
            if not math.isnan(d):
                accum.setdefault(c, []).append(d)
    if not accum:
        for run in runs:
            before = per_class_dict(run.eval_block, "before_prune")
            after = per_class_dict(run.eval_block, "after_finetune")
            if before or after:
                return union_class_ids(before, after)
        return []
    mean_drop = {c: sum(v) / len(v) for c, v in accum.items()}
    return sorted(mean_drop.keys(), key=lambda c: mean_drop[c], reverse=True)


def summarize_class_drops(drops: list[float]) -> dict[str, float]:
    valid = [d for d in drops if not math.isnan(d)]
    if not valid:
        return {"mean": MISSING, "max": MISSING, "p90": MISSING}
    valid_sorted = sorted(valid)
    p90_idx = max(0, int(math.ceil(0.9 * len(valid_sorted))) - 1)
    return {
        "mean": sum(valid) / len(valid),
        "max": max(valid),
        "p90": valid_sorted[p90_idx],
    }


def finetune_top1_history(run: RunRecord) -> tuple[list[int], list[float]]:
    history = ((run.data.get("finetune") or {}).get("post_prune") or {}).get("history") or []
    epochs: list[int] = []
    scores: list[float] = []
    for row in history:
        epochs.append(int(row.get("epoch", len(epochs) + 1)))
        val = row.get("val") or {}
        found = primary_metric(val)
        scores.append(found[1] if found else MISSING)
    return epochs, scores
