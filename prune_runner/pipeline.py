from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from prune_runner.config import ExperimentConfig, load_config
from prune_runner.eval.helpers import eval_top1, per_class_drop, top1_drop_value
from prune_runner.eval.run_eval import run_custom_metrics, run_eval
from prune_runner.model.build import build_model
from prune_runner.pruning.pruner import structured_prune
from prune_runner.pruning.schedule import cumulative_prune_targets, round_prune_ratio
from prune_runner.registry import ensure_project_on_path, load_plugin
from prune_runner.monitor import ExperimentMonitor
from prune_runner.results.flops import measure_compute
from prune_runner.results.writer import save_results
from prune_runner.train.checkpoint import save_stage_checkpoint
from prune_runner.train.config import TrainConfig
from prune_runner.train.freeze import set_all_trainable, set_trainable_whitelist
from prune_runner.train.loop import train_with_config
from prune_runner.train.step import get_training_step
from prune_runner.utils import count_params, pick_device, seed_everything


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


def _round_metrics(
    eval_initial: dict[str, Any],
    eval_at_round_start: dict[str, Any],
    eval_after_prune: dict[str, Any],
    eval_after_finetune: dict[str, Any] | None,
) -> dict[str, Any]:
    top1: dict[str, Any] = {
        "at_round_start": eval_top1(eval_at_round_start),
        "after_prune": eval_top1(eval_after_prune),
    }
    top1_drop: dict[str, Any] = {
        "after_prune_vs_initial": top1_drop_value(eval_initial, eval_after_prune),
        "after_prune_vs_round_start": top1_drop_value(eval_at_round_start, eval_after_prune),
    }
    per_class_accuracy: dict[str, Any] = {
        "at_round_start": dict((eval_at_round_start.get("per_class") or {})),
        "after_prune": dict((eval_after_prune.get("per_class") or {})),
    }
    if eval_after_finetune:
        top1["after_finetune"] = eval_top1(eval_after_finetune)
        top1_drop["after_finetune_vs_initial"] = top1_drop_value(eval_initial, eval_after_finetune)
        top1_drop["after_finetune_vs_round_start"] = top1_drop_value(
            eval_at_round_start, eval_after_finetune
        )
        per_class_accuracy["after_finetune"] = dict((eval_after_finetune.get("per_class") or {}))
    else:
        top1["after_finetune"] = None
        top1_drop["after_finetune_vs_initial"] = None
        top1_drop["after_finetune_vs_round_start"] = None
        per_class_accuracy["after_finetune"] = None
    return {
        "top1": top1,
        "top1_drop": top1_drop,
        "per_class_accuracy": per_class_accuracy,
    }


def _snapshot_model_stats(
    model: torch.nn.Module,
    example_inputs,
    *,
    params_before: int,
) -> dict[str, Any]:
    params = count_params(model)
    compute = measure_compute(model, example_inputs)
    removed = 1.0 - (params / params_before) if params_before > 0 else None
    return {
        "params": params,
        "param_fraction_removed_vs_initial": removed,
        "param_fraction_remaining_vs_initial": (params / params_before) if params_before > 0 else None,
        "flops": compute["flops"],
        "flops_fraction_vs_initial": None,  # filled by caller if initial flops known
        "compute": compute,
    }


def _sync_legacy_eval(results: dict[str, Any], *, finetune_enabled: bool) -> None:
    rounds = results.get("rounds") or []
    if not rounds:
        return
    last = rounds[-1]
    results["eval"]["after_prune_pre_finetune"] = last["eval"]["after_prune_pre_finetune"]
    if finetune_enabled and last["eval"].get("after_finetune") is not None:
        results["eval"]["after_finetune"] = last["eval"]["after_finetune"]
        if last.get("finetune"):
            results["finetune"]["post_prune"] = last["finetune"]
    else:
        aft = last["eval"].get("after_finetune")
        results["eval"]["after_finetune"] = (
            aft if aft is not None else last["eval"]["after_prune_pre_finetune"]
        )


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
    checkpoint_stage: str | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    start_epoch: int = 0,
    on_epoch_end=None,
) -> tuple[dict[str, Any], torch.optim.Optimizer | None, str | None]:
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
        on_epoch_end=on_epoch_end,
    )

    ck_path = None
    if save_ckpt:
        if checkpoint_stage is not None:
            stage = checkpoint_stage
        elif section_name == "pre_adapt":
            stage = "post_adapt"
        else:
            stage = "post_finetune"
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

    pruning_cfg = cfg.section("pruning")
    total_rounds = int(pruning_cfg.get("rounds", 1))
    total_ratio = float(pruning_cfg.get("ratio", 0.3))
    finetune_cfg = cfg.section("finetune")
    finetune_enabled = bool(finetune_cfg.get("enabled", True))
    cumulative_targets = cumulative_prune_targets(total_ratio, total_rounds)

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
        "rounds": [],
    }

    monitor = ExperimentMonitor(cfg, results_dir=results_dir, project_root=root)
    monitor.bind_results(results)
    monitor.install_interrupt_handler()
    if monitor.tensorboard_log_dir():
        results["metadata"]["tensorboard_log_dir"] = str(monitor.tensorboard_log_dir())

    # --- Pre-prune adaptation ---
    pre_cfg = cfg.section("pre_adapt")
    if bool(pre_cfg.get("enabled", True)):
        trainable = list(pre_cfg.get("trainable_modules") or [])
        if trainable:
            set_trainable_whitelist(model, trainable)
        else:
            set_all_trainable(model)
        pre_history: list[dict[str, Any]] = []
        tb_pre = monitor.make_train_epoch_callback(section="pre_adapt", round_idx=None)

        def _on_pre_adapt_epoch(record: dict[str, Any]) -> None:
            pre_history.append(dict(record))
            results["finetune"]["pre_adapt"] = {"history": pre_history}
            tb_pre(record)
            if monitor.flush_each_epoch:
                monitor.flush("pre_adapt_epoch")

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
            on_epoch_end=_on_pre_adapt_epoch,
        )
        results["finetune"]["pre_adapt"] = adapt_stats
        if ck:
            results["checkpoints"]["post_adapt"] = ck
        monitor.flush("pre_adapt")

    set_all_trainable(model)

    # --- Before prune ---
    results["eval"]["before_prune"] = run_eval(model, val_loader, device, cfg, num_classes)
    params_before = count_params(model)
    compute_before = measure_compute(model, example_inputs)
    results["compute"] = {"before_prune": compute_before}
    results["model"] = {"params_before": params_before}
    initial_flops = float(compute_before["flops"])
    monitor.log_eval("before_prune", results["eval"]["before_prune"], step=0)
    monitor.log_model_stats(
        "before_prune",
        params=params_before,
        flops=initial_flops,
        param_fraction_removed=0.0,
        step=0,
    )
    monitor.flush("before_prune")

    eval_initial = results["eval"]["before_prune"]
    prev_cumulative = 0.0
    for round_idx in range(total_rounds):
        round_ratio = round_prune_ratio(total_ratio, total_rounds, round_idx, prev_cumulative)
        cumulative = cumulative_targets[round_idx]
        print(
            f"Prune round {round_idx + 1}/{total_rounds}: "
            f"cumulative target {cumulative:.3f}, tp ratio {round_ratio:.4f}"
        )

        if round_idx == 0:
            eval_at_round_start = eval_initial
        else:
            eval_at_round_start = run_eval(model, val_loader, device, cfg, num_classes)

        structured_prune(model, example_inputs, cfg, pruning_ratio=round_ratio)
        prev_cumulative = cumulative

        eval_after_prune = run_eval(model, val_loader, device, cfg, num_classes)
        snap_prune = _snapshot_model_stats(model, example_inputs, params_before=params_before)
        snap_prune["flops_fraction_vs_initial"] = (
            float(snap_prune["flops"]) / initial_flops if initial_flops > 0 else None
        )

        round_rec: dict[str, Any] = {
            "round": round_idx,
            "round_pruning_ratio": round_ratio,
            "cumulative_pruning_ratio": cumulative,
            "eval": {
                "task": cfg.task,
                "at_round_start": eval_at_round_start,
                "after_prune_pre_finetune": eval_after_prune,
            },
            "per_class_drop": {
                "after_prune_vs_initial": per_class_drop(eval_initial, eval_after_prune),
                "after_prune_vs_round_start": per_class_drop(eval_at_round_start, eval_after_prune),
            },
            "model": {"after_prune": snap_prune},
            # Flat aliases (same objects as eval.* when applicable)
            "eval_after_prune": eval_after_prune,
            "model_after_prune": snap_prune,
            "params_after_prune": snap_prune["params"],
            "compute_after_prune": snap_prune["compute"],
        }
        if round_idx == 0:
            round_rec["eval"]["before_prune"] = eval_initial

        if save_ckpt:
            ck = save_stage_checkpoint(
                checkpoints_dir,
                f"post_prune_r{round_idx}",
                cfg.stem,
                model=model,
                optimizer=None,
                extra={
                    "round": round_idx,
                    "note": "model only; new optimizer required after structural prune",
                },
            )
            results["checkpoints"][f"post_prune_r{round_idx}"] = ck
            round_rec["checkpoint_post_prune"] = ck

        round_rec["metrics"] = _round_metrics(
            eval_initial,
            eval_at_round_start,
            eval_after_prune,
            None,
        )
        results["rounds"].append(round_rec)
        _sync_legacy_eval(results, finetune_enabled=finetune_enabled)
        monitor.log_round_eval(
            round_idx,
            cumulative,
            stage="after_prune",
            metrics=eval_after_prune,
            top1_drop=round_rec["metrics"]["top1_drop"].get("after_prune_vs_initial"),
            per_class_drop=round_rec["per_class_drop"].get("after_prune_vs_initial"),
        )
        monitor.log_model_stats(
            f"round_{round_idx}_after_prune",
            params=snap_prune["params"],
            flops=float(snap_prune["flops"]),
            param_fraction_removed=snap_prune.get("param_fraction_removed_vs_initial"),
            step=int(cumulative * 1000) + round_idx,
        )
        monitor.flush(f"round_{round_idx}_after_prune")

        if finetune_enabled:
            round_rec["finetune"] = {"history": [], "status": "running"}
            tb_ft = monitor.make_train_epoch_callback(section="finetune", round_idx=round_idx)

            def _on_finetune_epoch(record: dict[str, Any]) -> None:
                round_rec["finetune"]["history"].append(dict(record))
                results["rounds"][-1] = round_rec
                tb_ft(record)
                if monitor.flush_each_epoch:
                    monitor.flush(f"round_{round_idx}_finetune_epoch")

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
                checkpoint_stage=f"post_finetune_r{round_idx}",
                optimizer=None,
                on_epoch_end=_on_finetune_epoch,
            )
            eval_after_finetune = run_eval(model, val_loader, device, cfg, num_classes)
            snap_ft = _snapshot_model_stats(model, example_inputs, params_before=params_before)
            snap_ft["flops_fraction_vs_initial"] = (
                float(snap_ft["flops"]) / initial_flops if initial_flops > 0 else None
            )
            round_rec["finetune"] = ft_stats
            round_rec["eval"]["after_finetune"] = eval_after_finetune
            round_rec["per_class_drop"]["after_finetune_vs_initial"] = per_class_drop(
                eval_initial, eval_after_finetune
            )
            round_rec["per_class_drop"]["after_finetune_vs_round_start"] = per_class_drop(
                eval_at_round_start, eval_after_finetune
            )
            round_rec["model"]["after_finetune"] = snap_ft
            round_rec["eval_after_finetune"] = eval_after_finetune
            round_rec["model_after_finetune"] = snap_ft
            round_rec["params_after_finetune"] = snap_ft["params"]
            round_rec["compute_after_finetune"] = snap_ft["compute"]
            if ck:
                results["checkpoints"][f"post_finetune_r{round_idx}"] = ck
                round_rec["checkpoint_post_finetune"] = ck
        else:
            round_rec["eval"]["after_finetune"] = None

        round_rec["metrics"] = _round_metrics(
            eval_initial,
            eval_at_round_start,
            eval_after_prune,
            round_rec["eval"].get("after_finetune"),
        )
        results["rounds"][-1] = round_rec
        _sync_legacy_eval(results, finetune_enabled=finetune_enabled)
        if finetune_enabled and round_rec["eval"].get("after_finetune"):
            monitor.log_round_eval(
                round_idx,
                cumulative,
                stage="after_finetune",
                metrics=round_rec["eval"]["after_finetune"],
                top1_drop=round_rec["metrics"]["top1_drop"].get("after_finetune_vs_initial"),
                per_class_drop=round_rec["per_class_drop"].get("after_finetune_vs_initial"),
            )
            if round_rec.get("model", {}).get("after_finetune"):
                snap_ft = round_rec["model"]["after_finetune"]
                monitor.log_model_stats(
                    f"round_{round_idx}_after_finetune",
                    params=snap_ft["params"],
                    flops=float(snap_ft["flops"]),
                    param_fraction_removed=snap_ft.get("param_fraction_removed_vs_initial"),
                    step=int(cumulative * 1000) + round_idx,
                )
        monitor.flush(f"round_{round_idx}_complete")

    results["model"]["params_after"] = count_params(model)
    results["compute"]["after_prune"] = measure_compute(model, example_inputs)

    _sync_legacy_eval(results, finetune_enabled=finetune_enabled)

    # Legacy single-checkpoint keys (last round)
    if save_ckpt:
        if f"post_prune_r{total_rounds - 1}" in results["checkpoints"]:
            results["checkpoints"]["post_prune"] = results["checkpoints"][f"post_prune_r{total_rounds - 1}"]
        if finetune_enabled and f"post_finetune_r{total_rounds - 1}" in results["checkpoints"]:
            results["checkpoints"]["post_finetune"] = results["checkpoints"][f"post_finetune_r{total_rounds - 1}"]

    pruning_record = dict(pruning_cfg)
    pruning_record["cumulative_targets"] = cumulative_targets
    results["pruning"] = pruning_record
    results["custom_metrics"] = run_custom_metrics(model, val_loader, device, cfg)

    live_path = monitor.finalize()
    if live_path is not None:
        out_path = live_path
    else:
        out_path = save_results(results_dir, cfg.stem, results)
        print(f"Results saved to {out_path}")
    return results
