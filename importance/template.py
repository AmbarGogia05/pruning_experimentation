"""
Boilerplate for a custom filter-importance metric.

Copy this file, implement __call__, and reference it from YAML:
  pruning:
    importance: importance.my_metric
    importance_kwargs: {}
"""

from __future__ import annotations

from typing import Any

import torch
import torch_pruning as tp


class MyImportance(tp.importance.Importance):
    def __init__(self) -> None:
        pass

    def __call__(self, group) -> torch.Tensor:
        # Return 1-D tensor with one score per channel in this dependency group.
        raise NotImplementedError("Implement importance scoring for this group")


def build(cfg: dict[str, Any] | None = None) -> tp.importance.Importance:
    return MyImportance()
