from __future__ import annotations

import torch.nn as nn


def resolve_module(model: nn.Module, path: str) -> nn.Module:
    """Resolve dotted module path, e.g. layer2.0.conv1."""
    if not path:
        raise ValueError("Empty module path")
    current: nn.Module = model
    for part in path.split("."):
        if not hasattr(current, part):
            raise AttributeError(f"Model has no submodule '{part}' in path '{path}'")
        current = getattr(current, part)
        if not isinstance(current, nn.Module):
            raise TypeError(f"'{path}' resolved to non-module at '{part}': {type(current)}")
    return current


def resolve_modules(model: nn.Module, paths: list[str]) -> list[nn.Module]:
    return [resolve_module(model, p) for p in paths]


def list_prunable_modules(
    model: nn.Module,
    module_types: tuple[type, ...] = (nn.Conv2d, nn.Linear),
) -> list[tuple[str, nn.Module]]:
    out: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if name and isinstance(module, module_types):
            out.append((name, module))
    return out
