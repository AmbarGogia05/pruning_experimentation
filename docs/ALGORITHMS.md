# Algorithms reference

This document describes the **important algorithms implemented in this repo** as pseudocode aligned with the current code (`prune_runner/`, `run.py`, plugins). Use it to verify behavior matches your expectations before changing YAML or interpreting results.

**Scope:** orchestration and metrics we own. **Structured pruning inside each round** is delegated to [Torch-Pruning](https://github.com/VainF/Torch-Pruning) (`BasePruner` + dependency graph); we document what we pass in and what we assume.

---

## 1. End-to-end experiment (`run_experiment`)

**Source:** `prune_runner/pipeline.py`

### Intent

Run one YAML experiment: optional head adaptation → baseline eval → repeated **(prune → optional finetune)** rounds → save JSON + checkpoints.

### Control knobs (YAML)

| Key | Meaning |
|-----|---------|
| `pre_adapt.enabled` | Train before any prune/eval baseline |
| `pruning.ratio` | **Total** fraction of **original** output channels to remove (linear schedule over rounds) |
| `pruning.rounds` | Number of outer prune passes |
| `finetune.enabled` | If true, run `finetune` training after **each** prune round |
| `pruning.importance` | Plugin path (e.g. L1 / L2 magnitude) |
| `pruning.ignored_modules` | Module paths never pruned |
| `pruning.round_to` | Optional; snap **remaining** channel counts to multiples of N (Torch-Pruning) |

There is **no** separate `iterative_steps` in config. Each prune round = **one** `pruner.step()`.

### Pseudocode

```
function RUN_EXPERIMENT(config_path, dry_run):
    cfg ← LOAD_CONFIG(config_path)
    SEED(cfg.run.seed)
    device ← PICK_DEVICE(cfg.run.device)

    built ← BUILD_MODEL(cfg, device)          # torchvision or model_plugins/*
    model ← built.model
    example_inputs ← built.example_inputs
    if dry_run: return

    train_loader, val_loader, data_meta ← DATA_PLUGIN.get_dataloaders(cfg)
    num_classes ← built.num_classes or data_meta.num_classes
    step_fn ← GET_TRAINING_STEP(built.training_module)

    rounds ← cfg.pruning.rounds default 1
    total_ratio ← cfg.pruning.ratio
    finetune_enabled ← cfg.finetune.enabled default true
    cumulative_targets ← LINEAR_TARGETS(total_ratio, rounds)
    # e.g. ratio=0.3, rounds=3 → [0.1, 0.2, 0.3]

    results ← empty structure

    # --- Optional pre-adapt ---
    if cfg.pre_adapt.enabled:
        if cfg.pre_adapt.trainable_modules non-empty:
            FREEZE_ALL_EXCEPT(model, those modules)
        else:
            TRAINABLE_ALL(model)
        stats ← TRAIN_STAGE(model, section="pre_adapt")
        SAVE checkpoint post_adapt (model_object + architecture + optimizer)
        results.finetune.pre_adapt ← stats

    TRAINABLE_ALL(model)

    # --- Baseline ---
    results.eval.before_prune ← EVAL(model, val_loader)
    results.compute.before_prune ← FLOPS_AND_PARAMS(model, example_inputs)
    results.model.params_before ← COUNT_PARAMS(model)

    prev_cumulative ← 0

    for round_idx in 0 .. rounds-1:
        target_cum ← cumulative_targets[round_idx]
        # Convert "fraction of original removed so far" → TP ratio on *current* width
        round_ratio ← (target_cum - prev_cumulative) / (1 - prev_cumulative)

        STRUCTURED_PRUNE(model, example_inputs, cfg, pruning_ratio=round_ratio)
        prev_cumulative ← target_cum

        round_rec.eval_after_prune ← EVAL(model, val_loader)
        round_rec.model_after_prune ← PARAMS + FLOPS vs initial
        round_rec.params_after_prune / compute_after_prune ← shorthand copies

        SAVE checkpoint post_prune_r{round_idx} (model_object + state_dict + architecture JSON sidecar; no optimizer)

        if finetune_enabled:
            stats ← TRAIN_STAGE(model, section="finetune", optimizer=None)  # fresh optimizer
            round_rec.finetune ← stats (includes per-epoch history)
            round_rec.eval_after_finetune ← EVAL(model, val_loader)
            round_rec.model_after_finetune ← PARAMS + FLOPS vs initial
            SAVE checkpoint post_finetune_r{round_idx} (model_object + architecture + optimizer)

        APPEND round_rec to results.rounds

    results.model.params_after ← COUNT_PARAMS(model)
    results.compute.after_prune ← FLOPS_AND_PARAMS(model, example_inputs)

    # Legacy top-level eval keys = **last round only**
    last ← results.rounds[-1]
    results.eval.after_prune_pre_finetune ← last.eval_after_prune
    if finetune_enabled:
        results.eval.after_finetune ← last.eval_after_finetune
    else:
        results.eval.after_finetune ← last.eval_after_prune

    results.pruning ← cfg.pruning + cumulative_targets
    SAVE results/{stem}.json
```

### Alignment checklist

| You expect | Implemented? |
|------------|----------------|
| Total sparsity `ratio` split evenly across `rounds` (of **original** width) | Yes — `schedule.py` |
| Finetune between prune rounds, toggled by `finetune.enabled` | Yes |
| New optimizer after every prune (shapes change) | Yes — `optimizer=None` |
| Eval after each prune and after each finetune | Yes — in `results.rounds[]` |
| Params / FLOPs after each prune and finetune | Yes — `model_after_prune`, `model_after_finetune` |
| X-axis for filter curve | `cumulative_pruning_ratio` (target); optional `param_fraction_removed_vs_initial` (measured) |
| `after_prune_pre_finetune` = last round, right after prune | Yes |
| Multi-round history in top-level `eval` only for final round | Yes — use `rounds[]` for per-round |
| Full `per_class` every round (like separate sweep runs) | Yes — under `rounds[i].eval.*` |

### `results.rounds[]` — same data as separate sweep JSONs

Each round records **full classification eval** (`top1` + `per_class`) at:

| Key | Meaning |
|-----|---------|
| `eval.before_prune` | Global baseline (round 0 only) |
| `eval.at_round_start` | Val state before this round’s prune |
| `eval.after_prune_pre_finetune` | Right after prune (same name as single-run JSON) |
| `eval.after_finetune` | After finetune this round (if `finetune.enabled`) |

Plus precomputed `per_class_drop.*` (pp vs initial and vs round start), `metrics` (`top1`, `top1_drop`, `per_class_accuracy`), `model.*` stats, and `finetune.history`.

---

## 2. Pruning schedule (outer rounds)

**Source:** `prune_runner/pruning/schedule.py`

### Intent

Map **total** target channel removal and **round count** to per-round Torch-Pruning `pruning_ratio` arguments.

### Pseudocode

```
function LINEAR_TARGETS(total_ratio, rounds):
    # End-of-round cumulative fraction of **original** channels removed
    return [ ((i+1) / rounds) * total_ratio  for i in 0..rounds-1 ]

function ROUND_PRUNE_RATIO(total_ratio, rounds, round_idx, prev_cumulative):
    target ← LINEAR_TARGETS(total_ratio, rounds)[round_idx]
    delta ← target - prev_cumulative
    remaining ← 1 - prev_cumulative
    return delta / remaining
```

### Example

`ratio = 0.3`, `rounds = 3`:

| Round | Cumulative target | This round’s `round_ratio` (for TP) |
|-------|-------------------|-------------------------------------|
| 0 | 10% of original removed | 0.10 |
| 1 | 20% | 0.10 / 0.90 ≈ 0.111 |
| 2 | 30% | 0.10 / 0.80 = 0.125 |

This is **not** compound “15% of remaining twice”; it is linear slices of the **original** channel budget.

---

## 3. Structured prune (one round)

**Source:** `prune_runner/pruning/pruner.py`  
**Backend:** Torch-Pruning `BasePruner.step()`

### Intent

Remove lowest-importance **structured** filters (whole output channels on root conv modules), respecting coupled layers via DepGraph, optional per-module ratios and `round_to`.

### Pseudocode (our wrapper)

```
function STRUCTURED_PRUNE(model, example_inputs, cfg, pruning_ratio optional):
    importance ← LOAD_PLUGIN(cfg.pruning.importance).build(kwargs)
    ignored_layers ← RESOLVE_PATHS(cfg.pruning.ignored_modules)
    ratio_dict ← RESOLVE per-module overrides(cfg.pruning.ratio_by_module)
    ratio ← pruning_ratio or cfg.pruning.ratio

    pruner ← BasePruner(
        model, example_inputs,
        importance = importance,
        pruning_ratio = ratio,
        pruning_ratio_dict = ratio_dict,
        ignored_layers = ignored_layers,
        round_to = cfg.pruning.round_to or None,
        root_module_types = cfg.pruning.root_module_types default [Conv2d],
    )
    pruner.step()    # single step; modifies model in place
```

### Pseudocode (Torch-Pruning, conceptual)

```
function TP_STEP(model, target_pruning_ratio):
    BUILD dependency graph from example_inputs
    for each prunable group (coupled channels):
        scores ← importance(group)     # e.g. L1 norm per filter
        rank filters by score
        n_remove ← channels needed to meet target_pruning_ratio for this scope
        if round_to: snap **remaining** channel count to multiple of round_to
        PHYSICALLY remove those channels (resize conv weights, update graph)
```

### Alignment checklist

| You expect | Implemented? |
|------------|----------------|
| L1/L2 importance | Yes — `importance/builtin_l1.py`, `builtin_l2.py` → `GroupMagnitudeImportance` |
| Taylor / data-dependent importance | Not built-in; add plugin wrapping TP |
| Ignore `fc` / named modules | Yes — `ignored_modules` |
| `ratio` in YAML = exact parameter count removed | **No** — TP `pruning_ratio` is **channel** sparsity; param drop ≈ `1-(1-p)²` on conv blocks |
| `round_to` = exact ratio | **No** — rounds **surviving** channels down to multiple of N; can remove extra |
| Multiple TP steps per round without finetune | **No** — we call `step()` once; use `rounds` for iteration |

---

## 4. Importance metrics (plugins)

**Source:** `importance/builtin_l1.py`, `importance/builtin_l2.py`

### Pseudocode

```
function BUILD_L1(kwargs):
    p ← kwargs.p default 1
    return GroupMagnitudeImportance(p=p)   # sum |w| over group

function BUILD_L2(kwargs):
    p ← kwargs.p default 2
    return GroupMagnitudeImportance(p=p)   # sum w^2 over group
```

Torch-Pruning calls this **once per group per `step()`**. Weights are **not** updated between our outer rounds until **finetune** runs.

---

## 5. Training loop

**Source:** `prune_runner/train/loop.py`, called from `pipeline._run_train_stage`

### Intent

Standard supervised training for `epochs` with optional validation each epoch, cosine LR, early stopping.

### Pseudocode

```
function TRAIN_WITH_CONFIG(model, train_loader, train_cfg, step_fn, eval_fn optional, optimizer optional):
    model.train()
    optimizer ← optimizer or ADAMW/SGD(trainable params, lr, weight_decay)
    if train_cfg.lr_scheduler.enabled:
        scheduler ← CosineAnnealingLR(T_max=epochs, eta_min=min_lr)

    history ← []
    best_monitor ← ±inf depending on early_stopping.mode
    patience_counter ← 0

    for epoch in 1 .. train_cfg.epochs:
        loss_sum ← 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss ← step_fn(model, batch, device)    # default: cross_entropy(model(x), y)
            loss.backward()
            optional CLIP_GRAD(model, max_norm)
            optimizer.step()
            accumulate loss_sum

        train_loss ← loss_sum / num_samples
        val_metrics ← eval_fn() if eval_fn else None
        if scheduler: scheduler.step()

        APPEND {epoch, train_loss, val?, lr?} to history

        if early_stopping.enabled:
            current ← val_metrics[monitor] or train_loss
            if improved(current, best_monitor, min_delta):
                reset patience
                if restore_best_weights: best_state ← CPU copy of model.state_dict()
            else:
                patience_counter++
                if patience_counter >= patience: BREAK

    if early_stopping.enabled and restore_best_weights and best_state:
        model.load_state_dict(best_state)   # use best val_loss / val_top1 weights

    return stats (history, final_train_loss, early_stopping meta), optimizer
```

### Pre-adapt vs finetune

| Stage | Config section | Trainable params | Optimizer after stage |
|-------|----------------|------------------|------------------------|
| Pre-adapt | `pre_adapt` | Whitelist or all | Saved in `post_adapt` ckpt |
| Finetune | `finetune` | All | Saved per round in `post_finetune_r{k}` |

### Alignment checklist

| You expect | Implemented? |
|------------|----------------|
| Custom loss / detector forward | Yes — `training_step` on model plugin |
| Early stopping on `val_top1` / `val_loss` | Yes |
| Restore **model weights** to best epoch after early stopping | Yes — `restore_best_weights` (default `true`) |
| Restore **optimizer** to best epoch after early stopping | **No** — see limitation below |
| Resume finetune via `resume_train.py` (same shapes, no new prune) | Yes — loads saved `.pt`; optimizer may not match weights if early stopping ran |
| Restore optimizer after prune | **No** — invalid; pipeline always `optimizer=None` for next finetune |

### Limitation: best weights vs optimizer in finetune checkpoints

When `early_stopping.enabled` and `restore_best_weights: true` (default):

1. Each improving epoch snapshots **model weights** (CPU).
2. Training may stop early on a **later** epoch; weights are reloaded from the best epoch before eval and checkpoint write.
3. The **optimizer** `state_dict` in memory is still from the **last** epoch trained, not from the best epoch.

So `checkpoints/post_finetune_r{k}/{stem}.pt` and `post_adapt/{stem}.pt` can contain **best model weights** + **last-epoch Adam (or SGD) state**. Metadata `epoch` / `early_stopping.best_epoch` refer to the best epoch; optimizer tensors do not.

| Impact | Severity |
|--------|----------|
| Post-finetune eval, JSON, next **prune round** (new `optimizer=None`) | **None** — only weights matter |
| `resume_train.py` on that checkpoint | **Low–medium** — continued training may be slightly off until optimizer re-stabilizes |
| Expecting a bit-exact “resume from epoch *k*” | **Mismatch** — not supported without saving a separate best checkpoint (weights + optimizer) at improvement time |

Prune checkpoints (`post_prune_r{k}`) are **model-only** by design (shapes change); this limitation applies only to training-stage saves (`post_adapt`, `post_finetune_r{k}`).

---

## 6. Classification evaluation

**Source:** `prune_runner/eval/classification.py`

### Pseudocode

```
function EVALUATE_CLASSIFICATION(model, val_loader, num_classes):
    model.eval()
    correct, total ← 0
    per_class_correct[c], per_class_total[c] ← 0 for c in 0..num_classes-1

    for batch in val_loader:
        images, targets ← batch
        preds ← argmax(model(images))
        correct += count(preds == targets)
        total += batch_size
        for c in 0..num_classes-1:
            mask ← (targets == c)
            per_class_total[c] += sum(mask)
            per_class_correct[c] += sum((preds == targets) and mask)

    top1 ← 100 * correct / total
    per_class ← {}
    for c where per_class_total[c] > 0:
        per_class[str(c)] ← 100 * per_class_correct[c] / per_class_total[c]

    return { top1, per_class }
```

### Notes

- Metrics are **percent (0–100)**, not fractions.
- Classes with **zero** val images are **omitted** from `per_class` (not reported as 0%).
- `num_classes` must cover all label ids present; labels outside `0..num_classes-1` are not counted in per-class buckets.

---

## 7. Detection / custom metrics

**Source:** `prune_runner/eval/detection.py`, `run_custom_metrics`

### Pseudocode

```
function RUN_EVAL(task):
    if task == classification:
        return EVALUATE_CLASSIFICATION(...)
    if task in (detection, segmentation):
        merged ← {}
        for plugin in cfg.eval.metrics:
            merged.update(plugin.compute(model, val_loader, device, cfg))
        return merged

function RUN_CUSTOM_METRICS():
    for plugin in cfg.eval.custom_metrics:
        results[plugin_path] ← plugin.compute(...)
```

Detection has **no** built-in mAP; you must provide `metrics/*` plugins.

---

## 8. Resume training (`resume_train.py`)

### Intent

Continue training from `post_adapt` or `post_finetune` checkpoint. Checkpoints store **`model_object`** (exact pruned module), **`architecture`**, and optional optimizer state.

### Pseudocode

```
function RESUME_TRAIN(config, checkpoint_path, extra_epochs optional):
    payload ← TORCH_LOAD(checkpoint_path)
    if payload.model_object:
        model ← payload.model_object.to(device)
    else:
        model ← BUILD_MODEL(config)  # legacy: must match shapes
        model.load_state_dict(payload.model)
    optimizer ← NEW_OPTIMIZER(model, finetune or pre_adapt section)
    TRY optimizer.load_state_dict(payload.optimizer)

    TRAIN_WITH_CONFIG(..., start_epoch=payload.epoch, optimizer=optimizer, ...)
    SAVE checkpoint (model_object + architecture + optimizer)
```

**Inference:** `load_model_from_checkpoint(path)` or `python infer.py` — no prune replay.

**Cannot** resume from `post_prune_*` for finetune without a fresh optimizer; use `post_finetune_*` or load `model_object` from `post_prune_*` for eval-only.

---

## 9. Compute measurement

**Source:** `prune_runner/results/flops.py`

```
function MEASURE_COMPUTE(model, example_inputs):
    flops, params ← torch_pruning.utils.count_ops_and_params(model, example_inputs)
    return { flops, params }
```

Called **before** the round loop and **after** all rounds (final model).

---

## 10. Results plotting (optional)

**Source:** `plot_results.py`, `prune_runner/viz/`

Not part of training; reads `results/*.json`.

- **Single round** (`rounds` absent or length 1): bar charts of per-class drop and stage top-1.
- **Multi-file sweep**: `collect_sweep_runs` → `plot_sweep_runs` (class × ratio heatmaps, top-1 curves) keyed by `pruning.importance` and ratio (or `cumulative_pruning_ratio` when expanded from one file).
- **Multi-round trajectory** (one JSON, `len(rounds) ≥ 2`): same sweep PNGs as separate experiments (each round is one ratio point) plus `figures/{stem}/trajectory/*` line plots and heatmaps from stored `per_class_drop` / `metrics`.

---

## 11. High-level flow (diagram)

```mermaid
flowchart TD
    A[Load config + build model] --> B{pre_adapt.enabled?}
    B -->|yes| C[Train pre_adapt]
    B -->|no| D[Eval before_prune]
    C --> D
    D --> E[For round = 1..R]
    E --> F[Compute round_ratio from schedule]
    F --> G[Structured prune - TP step]
    G --> H[Eval after prune]
    H --> I{finetune.enabled?}
    I -->|yes| J[Train finetune - new optimizer]
    J --> K[Eval after finetune]
    I -->|no| L[Next round]
    K --> L
    L --> E
    E --> M[Save results JSON + checkpoints]
```

---

## 12. Known gaps vs a full research stack

| Feature | Status |
|---------|--------|
| Outer prune ↔ finetune rounds | Implemented |
| Per-round ratio list (non-uniform slices) | Not implemented — only linear total/`rounds` |
| Taylor / activation importance plugin | Template only — use TP wrapper in new plugin |
| True COCO mAP for detection | Plugin stub |
| Incremental results JSON during run | Written once at end |
| Load optimizer across prune boundary | Intentionally not supported |

---

## File map

| Algorithm | Primary files |
|-----------|----------------|
| Experiment orchestration | `prune_runner/pipeline.py` |
| Round schedule | `prune_runner/pruning/schedule.py` |
| Prune wrapper | `prune_runner/pruning/pruner.py` |
| Training | `prune_runner/train/loop.py`, `train/step.py` |
| Classification eval | `prune_runner/eval/classification.py` |
| Importance | `importance/builtin_l1.py`, `builtin_l2.py` |
| Resume | `resume_train.py` |

When behavior changes, update **this file** and the README pipeline table together.
