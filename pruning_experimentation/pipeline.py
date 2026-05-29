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
from pruning_experimentation.results.writer import save_results
from pruning_experimentation.train.checkpoint import save_stage_checkpoint
from pruning_experimentation.train.config import TrainConfig
from pruning_experimentation.train.freeze import set_all_trainable, set_trainable_whitelist
from pruning_experimentation.train.loop import train_with_config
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


def _make_eval_fn(model, val_loader, device, cfg, num_classes):
    def eval_fn():
        model.eval()
        metrics = run_eval(model, val_loader, device, cfg, num_classes)
        model.train()
        return metrics

    return eval_fn


def _run_train_stage(
    *,
    model: torch.nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    cfg: ExperimentConfig,
    num_classes: int | None,
    section_name: str,
    step_fn,
    checkpoints_dir: Path,
    stem: str,
    save_ckpt: bool,
    optimizer: torch.optim.Optimizer | None = None,
    start_epoch: int = 0,
) -> tuple[dict[str, Any], torch.optim.Optimizer | None]:
    section = cfg.section(section_name)
    train_cfg = TrainConfig.from_section(section)
    eval_fn = None
    if train_cfg.early_stopping.enabled or train_cfg.lr_scheduler.enabled:
        eval_fn = _make_eval_fn(model, val_loader, device, cfg, num_classes)
    elif section.get("validate_each_epoch"):
        eval_fn = _make_eval_fn(model, val_loader, device, cfg, num_classes)

    stats, optimizer = train_with_config(
        model,
        train_loader,
        device,
        train_cfg,
        step_fn,
        val_loader=val_loader,
        eval_fn=eval_fn,
        start_epoch=start_epoch,
        optimizer=optimizer,
    )

    ck_path = None
    if save_ckpt:
        stage = "post_adapt" if section_name == "pre_adapt" else "post_finetune"
        ck_path = save_stage_checkpoint(
            checkpoints_dir,
            stage,
            stem,
            model=model,
            optimizer=optimizer,
            epoch=stats.get("early_stopping", {}).get("best_epoch", stats["epochs_run"]),
            extra={"train_stats": stats, "config_section": section_name},
        )
    return stats, optimizer, ck_path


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
        adapt_stats, _, ck = _run_train_stage(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            cfg=cfg,
            num_classes=num_classes,
            section_name="pre_adapt",
            step_fn=step_fn,
            checkpoints_dir=checkpoints_dir,
            stem=cfg.stem,
            save_ckpt=save_ckpt,
        )
        results["finetune"]["pre_adapt"] = adapt_stats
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

    # Optimizer state is invalid after structural prune (parameter shapes change).
    if save_ckpt:
        ck = save_stage_checkpoint(
            checkpoints_dir,
            "post_prune",
            cfg.stem,
            model=model,
            optimizer=None,
            extra={"note": "model only; optimizer not saved after structural prune"},
        )
        results["checkpoints"]["post_prune"] = ck

    results["eval"]["after_prune_pre_finetune"] = run_eval(model, val_loader, device, cfg, num_classes)

    # --- Post-prune finetune ---
    ft_stats, _, ck = _run_train_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        cfg=cfg,
        num_classes=num_classes,
        section_name="finetune",
        step_fn=step_fn,
        checkpoints_dir=checkpoints_dir,
        stem=cfg.stem,
        save_ckpt=save_ckpt,
    )
    results["finetune"]["post_prune"] = ft_stats
    if ck:
        results["checkpoints"]["post_finetune"] = ck

    results["eval"]["after_finetune"] = run_eval(model, val_loader, device, cfg, num_classes)
    results["pruning"] = cfg.section("pruning")
    results["custom_metrics"] = run_custom_metrics(model, val_loader, device, cfg)

    out_path = save_results(results_dir, cfg.stem, results)
    print(f"Results saved to {out_path}")
    return results
