from __future__ import annotations

from typing import Any

import torch.nn as nn
import torch_pruning as tp

from pruning_experimentation.config import ExperimentConfig
from pruning_experimentation.model.resolve import resolve_modules
from pruning_experimentation.registry import load_plugin


def _parse_root_module_types(names: list[str]) -> list[type]:
    import torch.nn as nn

    mapping: dict[str, type] = {
        "Conv2d": nn.Conv2d,
        "Conv1d": nn.Conv1d,
        "Conv3d": nn.Conv3d,
        "Linear": nn.Linear,
    }
    out: list[type] = []
    for name in names:
        if name not in mapping:
            raise ValueError(f"Unknown root_module_types entry: {name}")
        out.append(mapping[name])
    return out


def load_importance(cfg: ExperimentConfig) -> tp.importance.Importance:
    pruning = cfg.section("pruning")
    path = str(pruning.get("importance", "importance.builtin_l1"))
    kwargs = pruning.get("importance_kwargs") or {}
    module = load_plugin(path)
    if hasattr(module, "build"):
        return module.build(kwargs)
    if hasattr(module, "build_importance"):
        return module.build_importance(kwargs)
    raise AttributeError(f"Importance plugin {path} must define build(cfg) or build_importance(cfg)")


def structured_prune(
    model: nn.Module,
    example_inputs: torch.Tensor | tuple | dict,
    cfg: ExperimentConfig,
) -> None:
    pruning = cfg.section("pruning")
    importance = load_importance(cfg)

    ignored_paths = pruning.get("ignored_modules") or []
    ignored_layers = resolve_modules(model, list(ignored_paths)) if ignored_paths else []

    ratio_by_path = pruning.get("ratio_by_module") or {}
    pruning_ratio_dict = {resolve_modules(model, [k])[0]: float(v) for k, v in ratio_by_path.items()}

    root_names = pruning.get("root_module_types") or ["Conv2d"]
    root_module_types = _parse_root_module_types(list(root_names))

    pruner = tp.pruner.BasePruner(
        model,
        example_inputs=example_inputs,
        importance=importance,
        pruning_ratio=float(pruning.get("ratio", 0.3)),
        pruning_ratio_dict=pruning_ratio_dict or None,
        ignored_layers=ignored_layers,
        round_to=int(pruning.get("round_to", 8)),
        iterative_steps=int(pruning.get("iterative_steps", 1)),
        root_module_types=root_module_types,
    )

    steps = int(pruning.get("iterative_steps", 1))
    for _ in range(steps):
        pruner.step()
