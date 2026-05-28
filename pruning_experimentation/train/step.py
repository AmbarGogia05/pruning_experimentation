from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def training_step_default(model: nn.Module, batch, device: torch.device) -> torch.Tensor:
    if isinstance(batch, (list, tuple)):
        images, targets = batch[0], batch[1]
    else:
        raise ValueError("Default training step expects (images, targets) batch")
    images = images.to(device)
    targets = targets.to(device)
    logits = model(images)
    return F.cross_entropy(logits, targets)


def get_training_step(training_module: Any | None):
    if training_module is not None and hasattr(training_module, "training_step"):
        return training_module.training_step
    return training_step_default
