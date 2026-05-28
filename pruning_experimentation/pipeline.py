from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from pruning_experimentation.config import ExperimentConfig, load_config
from pruning_experimentation.eval.run_eval import run_custom_metrics, run_eval
from pruning_experimentation.model.build import build_model
from pruning_experimentation.pruning.pruner import structured_prune
from pruning_experimentation.registry import ensure_project_on_path, load_plugin
from pruning_experimentation.results.flops import measure_compute
from pruning_experimentation.results.writer import save_results, unique_path
from pruning_experimentation.train.freeze import set_all_trainable, set_trainable_whitelist
from pruning_experimentation.train.loop import train_epochs
from pruning_experimentation.train.step import get_training_step
from pruning_experimentation.utils import count_params, pick_device, seed_everything


def _load_dataloaders(cfg: ExperimentConfig):
    data_cfg = cfg.section("data")
    plugin = data_cfg.get("plugin")
    if not plugin:
        raise ValueError("data.plugin is required (e.g. data_plugins.imagefolder)")
    plugin = str(plugin)
    module = load_plugin(plugin)
    if not hasattr(module, "get_dataloaders"):
        raise AttributeError(f"Data plugin {plugin} must define get_dataloaders(cfg)")
    return module.get_dataloaders(cfg)


def _maybe_save_checkpoint(
    enabled: bool,
    root: Path,
    stage: str,
    stem: str,
    model: torch.nn.Module,
) -> str | None:
    if not enabled:
        return None
    path = unique_path(root / stage, stem, ".pt")
    torch.save({"model": model.state_dict()}, path)
    return str(path)


def run_experiment(config_path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    ensure_project_on_path()
    cfg = load_config(config_path)
    run_cfg = cfg.section("run")
    seed = int(run_cfg.get("seed", 42))
    seed_everything(seed)
    device = pick_device(str(run_cfg.get("device", "auto")))

    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    checkpoints_dir = root / "checkpoints"
    output_cfg = cfg.section("output")
    save_ckpt = bool(output_cfg.get("save_checkpoints", True))

    print(f"Config: {cfg.path}")
    print(f"Task: {cfg.task} | Device: {device} | Stem: {cfg.stem}")

    built = build_model(cfg, device)
    model = built.model.to(device)
    example_inputs = built.example_inputs
    if isinstance(example_inputs, torch.Tensor):
        example_inputs = example_inputs.to(device)

    if dry_run:
        print("Dry run: model built, skipping train/prune/eval.")
        return {"dry_run": True, "stem": cfg.stem}

    train_loader, val_loader, data_meta = _load_dataloaders(cfg)
    num_classes = built.num_classes or data_meta.get("num_classes")
    step_fn = get_training_step(built.training_module)

    results: dict[str, Any] = {
        "metadata": {
            "config_path": str(cfg.path),
            "stem": cfg.stem,
            "task": cfg.task,
            "device": str(device),
            "seed": seed,
        },
        "checkpoints": {},
        "eval": {"task": cfg.task},
        "finetune": {},
    }

    # --- Pre-prune adaptation ---
    pre_cfg = cfg.section("pre_adapt")
    if bool(pre_cfg.get("enabled", True)):
        trainable = list(pre_cfg.get("trainable_modules") or [])
        if trainable:
            set_trainable_whitelist(model, trainable)
        else:
            set_all_trainable(model)
        adapt_stats = train_epochs(
            model,
            train_loader,
            device,
            epochs=int(pre_cfg.get("epochs", 1)),
            lr=float(pre_cfg.get("lr", 1e-3)),
            optimizer_name=str(pre_cfg.get("optimizer", "adamw")),
            step_fn=step_fn,
        )
        results["finetune"]["pre_adapt"] = adapt_stats
        ck = _maybe_save_checkpoint(save_ckpt, checkpoints_dir, "post_adapt", cfg.stem, model)
        if ck:
            results["checkpoints"]["post_adapt"] = ck

    set_all_trainable(model)

    # --- Before prune ---
    results["eval"]["before_prune"] = run_eval(model, val_loader, device, cfg, num_classes)
    results["compute"] = {"before_prune": measure_compute(model, example_inputs)}
    results["model"] = {"params_before": count_params(model)}

    # --- Prune ---
    structured_prune(model, example_inputs, cfg)
    results["model"]["params_after"] = count_params(model)
    results["compute"]["after_prune"] = measure_compute(model, example_inputs)
    ck = _maybe_save_checkpoint(save_ckpt, checkpoints_dir, "post_prune", cfg.stem, model)
    if ck:
        results["checkpoints"]["post_prune"] = ck

    results["eval"]["after_prune_pre_finetune"] = run_eval(model, val_loader, device, cfg, num_classes)

    # --- Post-prune finetune ---
    ft_cfg = cfg.section("finetune")
    ft_stats = train_epochs(
        model,
        train_loader,
        device,
        epochs=int(ft_cfg.get("epochs", 1)),
        lr=float(ft_cfg.get("lr", 1e-3)),
        optimizer_name=str(ft_cfg.get("optimizer", "adamw")),
        step_fn=step_fn,
    )
    results["finetune"]["post_prune"] = ft_stats
    ck = _maybe_save_checkpoint(save_ckpt, checkpoints_dir, "post_finetune", cfg.stem, model)
    if ck:
        results["checkpoints"]["post_finetune"] = ck

    results["eval"]["after_finetune"] = run_eval(model, val_loader, device, cfg, num_classes)
    results["pruning"] = cfg.section("pruning")
    results["custom_metrics"] = run_custom_metrics(model, val_loader, device, cfg)

    out_path = save_results(results_dir, cfg.stem, results)
    print(f"Results saved to {out_path}")
    return results
