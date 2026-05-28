#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch.nn as nn

from pruning_experimentation.config import load_config
from pruning_experimentation.model.build import build_model
from pruning_experimentation.model.resolve import list_prunable_modules
from pruning_experimentation.registry import ensure_project_on_path
from pruning_experimentation.utils import pick_device


def main() -> None:
    ensure_project_on_path()
    parser = argparse.ArgumentParser(description="List prunable module paths for a config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--types", nargs="*", default=["Conv2d", "Linear"])
    args = parser.parse_args()

    type_map = {"Conv2d": nn.Conv2d, "Linear": nn.Linear, "Conv1d": nn.Conv1d, "Conv3d": nn.Conv3d}
    module_types = tuple(type_map[name] for name in args.types)

    cfg = load_config(args.config)
    device = pick_device(str(cfg.section("run").get("device", "auto")))
    built = build_model(cfg, device)

    print(f"Model builder: {cfg.section('model').get('builder')}")
    print(f"Prunable modules ({', '.join(args.types)}):")
    for name, _ in list_prunable_modules(built.model, module_types=module_types):
        print(f"  {name}")


if __name__ == "__main__":
    main()
