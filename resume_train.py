#!/usr/bin/env python3
"""
Resume training from a checkpoint that includes model + optimizer state.

Use after early stopping or to extend finetune epochs without re-running the full pipeline.

Example:
  python resume_train.py \\
    --config configs/examples/resnet18_cls.yaml \\
    --checkpoint checkpoints/post_finetune/resnet18_cls.pt \\
    --epochs 10
"""
from __future__ import annotations

import argparse

import torch

from pathlib import Path

from pruning_experimentation.config import load_config
from pruning_experimentation.eval.run_eval import run_eval
from pruning_experimentation.model.build import build_model
from pruning_experimentation.pipeline import _load_dataloaders
from pruning_experimentation.registry import ensure_project_on_path
from pruning_experimentation.train.checkpoint import load_training_checkpoint, save_stage_checkpoint
from pruning_experimentation.train.config import TrainConfig
from pruning_experimentation.train.loop import train_with_config, make_optimizer
from pruning_experimentation.train.step import get_training_step
from pruning_experimentation.utils import pick_device, seed_everything


def main() -> None:
    ensure_project_on_path()
    parser = argparse.ArgumentParser(description="Resume finetune from a training checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="Path to .pt with model + optimizer")
    parser.add_argument("--epochs", type=int, default=None, help="Override finetune.epochs from config")
    parser.add_argument("--section", default="finetune", choices=["pre_adapt", "finetune"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_cfg = cfg.section("run")
    seed_everything(int(run_cfg.get("seed", 42)))
    device = pick_device(str(run_cfg.get("device", "auto")))

    built = build_model(cfg, device)
    model = built.model.to(device)
    train_loader, val_loader, data_meta = _load_dataloaders(cfg)
    num_classes = built.num_classes or data_meta.get("num_classes")
    step_fn = get_training_step(built.training_module)

    train_cfg = TrainConfig.from_section(cfg.section(args.section))
    if args.epochs is not None:
        train_cfg.epochs = args.epochs

    optimizer = make_optimizer(model, train_cfg)
    payload = load_training_checkpoint(args.checkpoint, model, optimizer)
    start_epoch = int(payload.get("epoch", 0))

    def eval_fn():
        model.eval()
        m = run_eval(model, val_loader, device, cfg, num_classes)
        model.train()
        return m

    eval_fn_use = eval_fn if train_cfg.early_stopping.enabled else None
    stats, optimizer = train_with_config(
        model,
        train_loader,
        device,
        train_cfg,
        step_fn,
        eval_fn=eval_fn_use,
        start_epoch=start_epoch,
        optimizer=optimizer,
    )

    root = Path(__file__).resolve().parent
    ck = save_stage_checkpoint(
        root / "checkpoints",
        f"resumed_{args.section}",
        cfg.stem,
        model=model,
        optimizer=optimizer,
        epoch=stats.get("early_stopping", {}).get("best_epoch", start_epoch + stats["epochs_run"]),
        extra={"train_stats": stats, "resumed_from": args.checkpoint},
    )
    print(f"Resume complete. checkpoint={ck}")
    print(f"final_train_loss={stats['final_train_loss']:.4f}")


if __name__ == "__main__":
    main()
