from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from prune_runner.results.writer import unique_path

CHECKPOINT_FORMAT_VERSION = 2


def architecture_summary(model: nn.Module) -> dict[str, Any]:
    """
    Serializable description of the pruned (or full) module at save time.

    ``state_dict_shapes`` is the ground truth for structural pruning — reload via
    ``model_object`` when possible, not by replaying the prune schedule.
    """
    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    return {
        "class": f"{model.__class__.__module__}.{model.__class__.__name__}",
        "param_count": sum(p.numel() for p in model.parameters()),
        "trainable_param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "num_tensors": len(shapes),
        "state_dict_shapes": shapes,
    }


def _torch_load(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict checkpoint at {path}, got {type(payload)}")
    return payload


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
    """
    Save weights, full module (pruned architecture), and shape metadata.

    Keys:
      - ``model``: ``state_dict`` (backward compatible)
      - ``model_object``: full ``nn.Module`` after structural prune / train
      - ``architecture``: ``state_dict_shapes`` and param counts for inspection
    """
    arch = architecture_summary(model)
    payload: dict[str, Any] = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "model": model.state_dict(),
        "model_object": model,
        "architecture": arch,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "stage": stage,
        "stem": stem,
    }
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    arch_path = path.with_name(path.name + ".architecture.json")
    _write_architecture_json(arch_path, arch, stage=stage, stem=stem, epoch=epoch)
    return path


def _write_architecture_json(
    path: Path,
    arch: dict[str, Any],
    *,
    stage: str,
    stem: str,
    epoch: int,
) -> None:
    import json

    doc = {
        "stage": stage,
        "stem": stem,
        "epoch": epoch,
        **arch,
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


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


def load_model_from_checkpoint(
    path: str | Path,
    device: torch.device | str | None = None,
    *,
    model_template: nn.Module | None = None,
    strict: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Restore a model for inference or resume.

    Prefer the embedded ``model_object`` (exact pruned architecture).
    Fall back to ``state_dict`` into ``model_template`` for legacy checkpoints.
    """
    payload = _torch_load(path)

    if payload.get("model_object") is not None:
        model = payload["model_object"]
        if not isinstance(model, nn.Module):
            raise TypeError(f"checkpoint model_object is not nn.Module: {type(model)}")
        if device is not None:
            model = model.to(device)
        return model, payload

    state = payload.get("model")
    if state is None:
        raise KeyError(f"Checkpoint {path} has no model_object or model state_dict")

    if model_template is None:
        raise ValueError(
            f"Checkpoint {path} has no model_object (legacy format). "
            "Build a model from config and pass model_template=..., or re-save from a current run."
        )
    model_template.load_state_dict(state, strict=strict)
    if device is not None:
        model_template = model_template.to(device)
    return model_template, payload


def load_training_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """
    Load into an existing ``model`` (and optional ``optimizer``).

    If the file contains ``model_object``, copies its ``state_dict`` into ``model``
    so the caller's module must already match the pruned architecture.
    """
    payload = _torch_load(path)
    source = payload.get("model_object")
    if isinstance(source, nn.Module):
        model.load_state_dict(source.state_dict(), strict=strict)
    else:
        model.load_state_dict(payload["model"], strict=strict)

    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
