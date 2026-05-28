from __future__ import annotations

import torch.nn as nn
from torch.utils.data import DataLoader

from pruning_experimentation.config import ExperimentConfig
from pruning_experimentation.registry import load_plugin


def evaluate_detection(
    model: nn.Module,
    val_loader: DataLoader,
    device,
    cfg: ExperimentConfig,
) -> dict:
    eval_cfg = cfg.section("eval")
    metric_paths = list(eval_cfg.get("metrics") or [])
    if not metric_paths:
        raise ValueError(
            "task=detection requires eval.metrics plugins, e.g. [metrics.template_coco_map]"
        )

    merged: dict = {}
    for path in metric_paths:
        module = load_plugin(path)
        if not hasattr(module, "compute"):
            raise AttributeError(f"Metric plugin {path} must define compute(model, val_loader, device, cfg)")
        result = module.compute(model, val_loader, device, cfg)
        if not isinstance(result, dict):
            raise TypeError(f"Metric plugin {path} must return a dict")
        merged.update(result)
    return merged
