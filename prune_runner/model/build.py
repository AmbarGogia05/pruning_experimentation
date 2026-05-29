from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torchvision import models

from prune_runner.config import ExperimentConfig
from prune_runner.registry import load_plugin


@dataclass
class BuiltModel:
    model: nn.Module
    example_inputs: torch.Tensor | tuple | dict
    num_classes: int | None = None
    training_module: Any | None = None


def _example_tensor(cfg: ExperimentConfig, device: torch.device) -> torch.Tensor:
    shape = cfg.section("model").get("example_input", {}).get("shape", [1, 3, 224, 224])
    return torch.randn(*shape, device=device)


def _replace_classifier(model: nn.Module, num_classes: int) -> None:
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return
    if hasattr(model, "classifier"):
        clf = model.classifier
        if isinstance(clf, nn.Sequential):
            last = clf[-1]
            if isinstance(last, nn.Linear):
                clf[-1] = nn.Linear(last.in_features, num_classes)
                return
        if isinstance(clf, nn.Linear):
            model.classifier = nn.Linear(clf.in_features, num_classes)
            return
    raise ValueError("Could not replace classifier head for this model")


def _load_torchvision(builder: str, weights: Any, num_classes: int | None) -> nn.Module:
    # builder like torchvision.resnet18
    if not builder.startswith("torchvision."):
        raise ValueError(f"Expected torchvision.* builder, got {builder}")
    fn_name = builder.split(".", 1)[1]
    if not hasattr(models, fn_name):
        raise ValueError(f"Unknown torchvision model: {fn_name}")
    model_fn = getattr(models, fn_name)
    kwargs: dict[str, Any] = {}
    if weights:
        weights_enum = None
        if hasattr(models, str(weights)):
            weights_enum = getattr(models, str(weights))
        if weights_enum is not None:
            kwargs["weights"] = weights_enum
    model = model_fn(**kwargs)
    if num_classes is not None:
        _replace_classifier(model, num_classes)
    return model


def build_model(cfg: ExperimentConfig, device: torch.device) -> BuiltModel:
    model_cfg = cfg.section("model")
    builder = str(model_cfg.get("builder", "torchvision.resnet18"))
    weights = model_cfg.get("weights")
    num_classes = model_cfg.get("num_classes")

    if builder.startswith("torchvision."):
        model = _load_torchvision(builder, weights, num_classes)
        example_inputs = _example_tensor(cfg, device)
        return BuiltModel(model=model, example_inputs=example_inputs, num_classes=num_classes)

    module = load_plugin(builder)
    if not hasattr(module, "build_model"):
        raise AttributeError(f"Model plugin {builder} must define build_model(cfg, device)")
    result = module.build_model(cfg, device)
    if hasattr(result, "model"):
        built = result
        example_inputs = getattr(built, "example_inputs", None)
        if example_inputs is None:
            example_inputs = _example_tensor(cfg, device)
        return BuiltModel(
            model=built.model,
            example_inputs=example_inputs,
            num_classes=getattr(built, "num_classes", num_classes),
            training_module=module,
        )
    raise TypeError(f"build_model in {builder} must return ModelBuildResult or compatible object")
