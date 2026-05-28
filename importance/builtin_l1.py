from __future__ import annotations

from typing import Any

import torch_pruning as tp


def build(cfg: dict[str, Any] | None = None) -> tp.importance.Importance:
    cfg = cfg or {}
    return tp.importance.GroupMagnitudeImportance(p=int(cfg.get("p", 1)))
