from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from pruning_experimentation.results.writer import unique_path


def save_training_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    stage: str,
    stem: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "stage": stage,
        "stem": stem,
    }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def save_stage_checkpoint(
    checkpoints_dir: Path,
    stage: str,
    stem: str,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    path = unique_path(checkpoints_dir / stage, stem, ".pt")
    save_training_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=epoch if epoch is not None else -1,
        stage=stage,
        stem=stem,
        extra=extra,
    )
    return str(path)


def load_training_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model"], strict=strict)
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
