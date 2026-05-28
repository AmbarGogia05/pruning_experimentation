from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
from torch.optim import AdamW, SGD
from torch.utils.data import DataLoader
from tqdm import tqdm


def _make_optimizer(model: nn.Module, name: str, lr: float) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    name = (name or "adamw").lower()
    if name == "sgd":
        return SGD(params, lr=lr, momentum=0.9)
    return AdamW(params, lr=lr)


def train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    optimizer_name: str,
    step_fn: Callable,
) -> dict[str, float]:
    model.train()
    optimizer = _make_optimizer(model, optimizer_name, lr)
    last_loss = 0.0
    for _ in range(epochs):
        running = 0.0
        total = 0
        for batch in tqdm(train_loader, desc="train", leave=False):
            optimizer.zero_grad(set_to_none=True)
            loss = step_fn(model, batch, device)
            loss.backward()
            optimizer.step()
            batch_size = batch[0].size(0) if isinstance(batch, (list, tuple)) else 1
            running += loss.item() * batch_size
            total += batch_size
        last_loss = running / max(total, 1)
    return {"final_train_loss": float(last_loss)}
