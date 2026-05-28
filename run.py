#!/usr/bin/env python3
from __future__ import annotations

import argparse

from pruning_experimentation.pipeline import run_experiment
from pruning_experimentation.registry import ensure_project_on_path


def main() -> None:
    ensure_project_on_path()
    parser = argparse.ArgumentParser(description="Run a structured pruning experiment from YAML config.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML")
    parser.add_argument("--dry-run", action="store_true", help="Build model and resolve config only")
    args = parser.parse_args()
    run_experiment(args.config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
