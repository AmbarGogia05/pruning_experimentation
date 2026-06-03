#!/usr/bin/env python3
"""
Run validation (or inspect architecture) from a checkpoint saved by the pruning pipeline.

Uses the embedded pruned ``model_object`` when present (no prune replay).

Example:
  python infer.py \\
    --config configs/simpsons/resnet_prune_1.yaml \\
    --checkpoint checkpoints/post_finetune_r7/resnet_prune_1.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from prune_runner.config import load_config
from prune_runner.eval.run_eval import run_eval
from prune_runner.pipeline import _load_dataloaders
from prune_runner.registry import ensure_project_on_path
from prune_runner.train.checkpoint import load_model_from_checkpoint
from prune_runner.utils import pick_device, seed_everything


def main() -> None:
    ensure_project_on_path()
    parser = argparse.ArgumentParser(description="Eval a saved pruning checkpoint.")
    parser.add_argument("--config", required=True, help="Same YAML used for the experiment")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt from checkpoints/")
    parser.add_argument(
        "--print-architecture",
        action="store_true",
        help="Print architecture summary and exit (no eval)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg.section("run").get("seed", 42)))
    device = pick_device(str(cfg.section("run").get("device", "auto")))

    model, payload = load_model_from_checkpoint(args.checkpoint, device=device)
    arch = payload.get("architecture") or {}
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"  stage={payload.get('stage')} epoch={payload.get('epoch')} params={arch.get('param_count')}")

    if args.print_architecture:
        print(json.dumps(arch, indent=2))
        return

    _, val_loader, data_meta = _load_dataloaders(cfg)
    num_classes = arch.get("num_classes") or data_meta.get("num_classes")
    metrics = run_eval(model, val_loader, device, cfg, num_classes)
    print("Validation metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
