"""
Detection model plugin template.

YAML:
  task: detection
  model:
    builder: model_plugins.template_detector
    weights: path/to.ckpt
    example_input:
      shape: [1, 3, 640, 640]
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ModelBuildResult:
    model: nn.Module
    example_inputs: torch.Tensor
    num_classes: int | None = None


def build_model(cfg, device) -> ModelBuildResult:
    raise NotImplementedError("Return your detector and example_inputs")


def training_step(model, batch, device) -> torch.Tensor:
    """Optional: detection loss for adapt/finetune loops."""
    raise NotImplementedError
