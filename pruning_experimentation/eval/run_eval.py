from __future__ import annotations

import torch.nn as nn
from torch.utils.data import DataLoader

from pruning_experimentation.config import ExperimentConfig
from pruning_experimentation.eval.classification import evaluate_classification
from pruning_experimentation.eval.detection import evaluate_detection
from pruning_experimentation.registry import load_plugin


def run_eval(
    model: nn.Module,
    val_loader: DataLoader,
    device,
    cfg: ExperimentConfig,
    num_classes: int | None,
) -> dict:
    task = cfg.task
    if task == "classification":
        return evaluate_classification(model, val_loader, device, num_classes=num_classes)
    if task in ("detection", "segmentation"):
        return evaluate_detection(model, val_loader, device, cfg)

    raise ValueError(f"Unsupported task: {task}")


def run_custom_metrics(
    model: nn.Module,
    val_loader: DataLoader,
    device,
    cfg: ExperimentConfig,
) -> dict:
    eval_cfg = cfg.section("eval")
    extra = list(eval_cfg.get("custom_metrics") or [])
    if cfg.task == "classification":
        # For classification, detection-style metrics list is separate
        pass
    merged: dict = {}
    for path in extra:
        module = load_plugin(path)
        if not hasattr(module, "compute"):
            raise AttributeError(f"Metric plugin {path} must define compute(...)")
        merged[path] = module.compute(model, val_loader, device, cfg)
    return merged
