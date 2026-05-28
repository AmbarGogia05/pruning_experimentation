from __future__ import annotations

import torch.nn as nn

from pruning_experimentation.model.resolve import resolve_modules


def set_trainable_whitelist(model: nn.Module, trainable_paths: list[str]) -> None:
    trainable = set(resolve_modules(model, trainable_paths)) if trainable_paths else set()
    for param in model.parameters():
        param.requires_grad = False
    for module in trainable:
        for param in module.parameters():
            param.requires_grad = True


def set_all_trainable(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True
