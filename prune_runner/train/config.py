from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EarlyStoppingConfig:
    enabled: bool = False
    patience: int = 5
    monitor: str = "val_top1"
    mode: str = "max"
    min_delta: float = 0.0
    restore_best_weights: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> EarlyStoppingConfig:
        raw = raw or {}
        mode = str(raw.get("mode", "max")).lower()
        if mode not in ("max", "min"):
            raise ValueError("early_stopping.mode must be 'max' or 'min'")
        return cls(
            enabled=bool(raw.get("enabled", False)),
            patience=int(raw.get("patience", 5)),
            monitor=str(raw.get("monitor", "val_top1")),
            mode=mode,
            min_delta=float(raw.get("min_delta", 0.0)),
            restore_best_weights=bool(raw.get("restore_best_weights", True)),
        )


@dataclass
class LrSchedulerConfig:
    enabled: bool = False
    name: str = "cosine"
    min_lr: float = 0.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> LrSchedulerConfig:
        raw = raw or {}
        return cls(
            enabled=bool(raw.get("enabled", False)),
            name=str(raw.get("name", "cosine")).lower(),
            min_lr=float(raw.get("min_lr", 0.0)),
        )


@dataclass
class TrainConfig:
    epochs: int = 1
    lr: float = 1e-3
    optimizer: str = "adamw"
    weight_decay: float = 0.0
    grad_clip: float | None = None
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    lr_scheduler: LrSchedulerConfig = field(default_factory=LrSchedulerConfig)

    @classmethod
    def from_section(cls, section: dict[str, Any]) -> TrainConfig:
        return cls(
            epochs=int(section.get("epochs", 1)),
            lr=float(section.get("lr", 1e-3)),
            optimizer=str(section.get("optimizer", "adamw")),
            weight_decay=float(section.get("weight_decay", 0.0)),
            grad_clip=(float(section["grad_clip"]) if section.get("grad_clip") is not None else None),
            early_stopping=EarlyStoppingConfig.from_dict(section.get("early_stopping")),
            lr_scheduler=LrSchedulerConfig.from_dict(section.get("lr_scheduler")),
        )
