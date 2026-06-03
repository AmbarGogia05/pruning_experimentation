from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from prune_runner.train.config import TrainConfig


def make_optimizer(model: nn.Module, train_cfg: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    name = train_cfg.optimizer.lower()
    if name == "sgd":
        return SGD(
            params,
            lr=train_cfg.lr,
            momentum=0.9,
            weight_decay=train_cfg.weight_decay,
        )
    return AdamW(
        params,
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )


def _snapshot_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _restore_model_state(model: nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> None:
    model.load_state_dict({k: v.to(device) for k, v in state.items()})


def _is_improvement(current: float, best: float, mode: str, min_delta: float) -> bool:
    if mode == "max":
        return current > best + min_delta
    return current < best - min_delta


def _monitor_value(
    monitor: str,
    train_loss: float,
    val_metrics: dict[str, Any] | None,
) -> float:
    if monitor == "train_loss":
        return train_loss
    if val_metrics is None:
        raise ValueError(f"early_stopping.monitor={monitor} requires validation each epoch")
    if monitor in val_metrics:
        return float(val_metrics[monitor])
    if monitor == "val_top1" and "top1" in val_metrics:
        return float(val_metrics["top1"])
    if monitor == "val_loss" and "val_loss" in val_metrics:
        return float(val_metrics["val_loss"])
    raise KeyError(f"Monitor '{monitor}' not found in validation metrics: {list(val_metrics.keys())}")


def train_with_config(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    train_cfg: TrainConfig,
    step_fn: Callable,
    *,
    val_loader: DataLoader | None = None,
    eval_fn: Callable[[], dict[str, Any]] | None = None,
    start_epoch: int = 0,
    optimizer: torch.optim.Optimizer | None = None,
    on_epoch_end: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], torch.optim.Optimizer]:
    model.train()
    optimizer = optimizer or make_optimizer(model, train_cfg)

    scheduler = None
    if train_cfg.lr_scheduler.enabled:
        if train_cfg.lr_scheduler.name != "cosine":
            raise ValueError(f"Unsupported lr_scheduler.name: {train_cfg.lr_scheduler.name}")
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(train_cfg.epochs, 1),
            eta_min=train_cfg.lr_scheduler.min_lr,
        )

    es = train_cfg.early_stopping
    best_monitor = float("-inf") if es.mode == "max" else float("inf")
    epochs_without_improvement = 0
    best_epoch = start_epoch
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    last_loss = 0.0
    stopped_early = False
    epochs_run = 0
    restored_best = False

    for epoch_idx in range(train_cfg.epochs):
        epoch_num = start_epoch + epoch_idx + 1
        running = 0.0
        total = 0
        for batch in tqdm(train_loader, desc=f"train e{epoch_num}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            loss = step_fn(model, batch, device)
            loss.backward()
            if train_cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            batch_size = batch[0].size(0) if isinstance(batch, (list, tuple)) else 1
            running += loss.item() * batch_size
            total += batch_size
        last_loss = running / max(total, 1)
        epochs_run += 1

        val_metrics = eval_fn() if eval_fn is not None else None
        record: dict[str, Any] = {
            "epoch": epoch_num,
            "train_loss": float(last_loss),
        }
        if val_metrics is not None:
            record["val"] = val_metrics

        if scheduler is not None:
            scheduler.step()
            record["lr"] = float(optimizer.param_groups[0]["lr"])

        history.append(record)
        if on_epoch_end is not None:
            on_epoch_end(dict(record))

        if es.enabled:
            current = _monitor_value(es.monitor, last_loss, val_metrics)
            record["monitor"] = current
            if _is_improvement(current, best_monitor, es.mode, es.min_delta):
                best_monitor = current
                best_epoch = epoch_num
                epochs_without_improvement = 0
                if es.restore_best_weights:
                    best_state = _snapshot_model_state(model)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= es.patience:
                    stopped_early = True
                    break

    if es.enabled and es.restore_best_weights and best_state is not None:
        _restore_model_state(model, best_state, device)
        restored_best = True
        model.train()
        print(
            f"Early stopping: restored best weights from epoch {best_epoch} "
            f"({es.monitor}={best_monitor:.6g})"
        )

    stats: dict[str, Any] = {
        "final_train_loss": float(last_loss),
        "epochs_run": epochs_run,
        "epochs_requested": train_cfg.epochs,
        "stopped_early": stopped_early,
        "history": history,
    }
    if es.enabled:
        stats["early_stopping"] = {
            "monitor": es.monitor,
            "mode": es.mode,
            "best_value": float(best_monitor),
            "best_epoch": best_epoch,
            "restore_best_weights": es.restore_best_weights,
            "restored_best_weights": restored_best,
        }
    return stats, optimizer


def train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    optimizer_name: str,
    step_fn: Callable,
) -> dict[str, float]:
    """Backward-compatible wrapper."""
    train_cfg = TrainConfig(epochs=epochs, lr=lr, optimizer=optimizer_name)
    stats, _ = train_with_config(model, train_loader, device, train_cfg, step_fn)
    return {"final_train_loss": stats["final_train_loss"]}
