from __future__ import annotations

import math
from typing import Any

PRIMARY_KEYS = ("top1", "mAP", "mAP_50", "mAP50")


def eval_top1(metrics: dict[str, Any]) -> float | None:
    for key in PRIMARY_KEYS:
        if key in metrics and isinstance(metrics[key], (int, float)):
            return float(metrics[key])
    return None


def top1_drop_value(before: dict[str, Any], after: dict[str, Any]) -> float | None:
    b = eval_top1(before)
    a = eval_top1(after)
    if b is None or a is None:
        return None
    return b - a


def per_class_drop(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float]:
    """Positive = accuracy lost (percentage points). Only classes present in both dicts."""
    before_pc = before.get("per_class") or {}
    after_pc = after.get("per_class") or {}
    out: dict[str, float] = {}
    for c in set(before_pc) | set(after_pc):
        if c in before_pc and c in after_pc:
            out[str(c)] = float(before_pc[c]) - float(after_pc[c])
    return out
