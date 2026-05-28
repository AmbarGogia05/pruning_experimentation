# Modular Structured-Pruning Runner — Final Plan

## North star

**All experimentation is structured pruning: remove whole conv filters (output channels), not individual weights.**

Torch-Pruning + DepGraph handles coupling (conv ↔ BN ↔ following conv). The runner makes it **easy** to choose:

- which **model** (custom builder),
- which **convs** to touch (`ignored_modules`, `ratio_by_module`),
- which **importance metric** ranks filters,
- **adapt / prune / recover** stages and what gets logged.

Unstructured (fine-grained) pruning is **out of scope**.

---

## Locked collaborative decisions

| Topic | Decision |
|-------|----------|
| Experiment config | **YAML** per run (hyperparams, ratios, ignored layers, importance, finetune stages) |
| Result file naming | **`results/{config_stem}.json`**, then `{stem}_001.json` if exists |
| Checkpoints | **`checkpoints/{stage}/{stem}.pt`** with same collision rule; stages: `pre_adapt`, `post_adapt`, `post_prune`, `post_finetune` |
| Layer references | **String paths in YAML** + **`list_modules`** CLI |
| Eval | **Three val evals** at every stage; metric depends on **`task`** (see below) |
| Classification eval | **Top-1 + per-class** always when `task: classification` |
| Detection eval | **mAP (and related)** via **`metrics/` plugins** when `task: detection` |
| Custom models | **`model_plugins/` in v1** — required for detection; optional shortcut for torchvision cls |
| `num_classes` | YAML **`model.num_classes`** for simple cls heads; detection heads defined in model plugin |
| Detection heads | **Supported** — prune backbone/neck convs; head conv modules configurable via `ignored_modules` / `ratio_by_module` |
| Head / new classes | **Pre-prune adaptation** on train **before** any accuracy is recorded |
| Freeze during adapt | **`trainable_modules` whitelist** — all other params frozen |
| `example_input` | **YAML shape required**; model builder **may override** for custom graphs |
| Importance | **Python plugins** in `importance/`; selected in YAML |
| Data | **Python plugins** in `data_plugins/` |
| Extra results | **Python plugins** in `metrics/` |
| Pruning scope (default) | **Conv-only roots** — `root_module_types=[Conv2d, …]`; heads often in `ignored_modules` |
| Gradient importance | **Optional `prepare()` hook** on importance plugin when you add Taylor/Fisher later |

---

## What YAML controls vs Python

### YAML (`configs/*.yaml`)

- **`task`:** `classification` | `detection` | `segmentation` (seg uses same plugin pattern as det for now)
- Model: `builder`, `weights`, `num_classes`, `example_input.shape`
- Data: `data.plugin`, batch size, plugin kwargs
- **Pre-prune adaptation:** epochs, lr, `trainable_modules`
- Pruning: `importance`, kwargs, global `ratio`, `ratio_by_module`, `ignored_modules`, `iterative_steps`, `round_to`
- **Post-prune finetune:** epochs, lr, optimizer
- Eval: **`eval.primary`** (built-in per task) + **`eval.metrics`** (extra plugins)
- Run: `seed`, `device`

Result/checkpoint **stem** = config filename without extension (e.g. `resnet18_baseline.yaml` → `resnet18_baseline`).

### Python plugins

| Directory | Purpose |
|-----------|---------|
| `model_plugins/` | Custom architectures + load weights |
| `data_plugins/` | `get_dataloaders(cfg)` |
| `importance/` | Filter importance: `build(cfg) -> tp.importance.Importance` |
| `metrics/` | Task metrics (mAP, mIoU) + optional extras |

---

## Tasks: classification vs detection

### Shared

- Same pipeline: **pre-adapt → eval → prune → eval → finetune → eval**
- Same structured **conv filter** pruning (DepGraph)
- Same YAML knobs for **which conv blocks** to prune

### Classification (`task: classification`)

- Model: torchvision or plugin; optional `num_classes` replaces `fc`
- Built-in eval: **top-1 + per-class** on val set
- Typical `ignored_modules`: `[fc]`
- Typical `trainable_modules` for pre-adapt: `[fc]` only (backbone frozen)

### Detection (`task: detection`)

- Model: **must** use `model_plugins/` (your detector graph)
- Built-in eval: runner calls **`eval.metrics`** plugins listed in YAML (e.g. `metrics.coco_map`)
- **Primary metric** stored at each stage as `mAP` / `mAP@0.5` (whatever plugin returns)
- Pruning:
  - **Default policy:** prune **backbone + neck** convs; **ignore detection head** conv modules unless you opt in
  - Head modules are still **Conv2d** — they are not special-cased by Torch-Pruning; you exclude them with `ignored_modules` (e.g. `head`, `bbox_head`, `det_head`)
  - To experiment on head: remove from `ignored_modules` and set `ratio_by_module` on those paths
- Pre-adapt:
  - Typical `trainable_modules`: head (+ optionally neck), backbone frozen
  - Train with **your detector loss** inside the model plugin or a `training/` hook (see below)

### Segmentation (`task: segmentation`)

- Same plugin contract as detection; primary metric via `metrics.miou` (or similar) plugin
- Documented in v1 plan; example plugin can land in Phase 3

---

## Detection: model plugin contract

```python
# model_plugins/my_detector.py

from dataclasses import dataclass
import torch.nn as nn

@dataclass
class ModelBuildResult:
    model: nn.Module
    example_inputs: torch.Tensor | tuple | dict  # for DepGraph + FLOPs
    # optional metadata for eval/train plugins
    num_classes: int | None = None

def build_model(cfg) -> ModelBuildResult:
    model = ...
    # load cfg.model.weights
    example_inputs = torch.randn(1, 3, 640, 640)  # overrides YAML if provided
    return ModelBuildResult(model=model, example_inputs=example_inputs, num_classes=80)
```

**Training / loss:** Detection finetune cannot assume `CrossEntropyLoss` on a single logits tensor. The runner supports:

```python
# Optional on same module:
def training_step(model, batch, device) -> torch.Tensor:
    """Return scalar loss for adapt/finetune loops."""
    ...
```

If omitted, runner falls back to classification-style `model(images)` + CE (cls only).

---

## Detection: metrics plugin contract

Called at **each of the three eval stages** with the same signature:

```python
# metrics/coco_map.py

def compute(model, val_loader, device, cfg) -> dict:
    """
    Run model in eval mode over val_loader, aggregate predictions, return metrics.
    Example return: {"mAP": 0.35, "mAP_50": 0.52, "mAP_75": 0.38}
    """
    ...
```

Results JSON structure (detection):

```json
"eval": {
  "task": "detection",
  "before_prune": { "mAP": 0.32, "mAP_50": 0.48 },
  "after_prune_pre_finetune": { "mAP": 0.28, "mAP_50": 0.44 },
  "after_finetune": { "mAP": 0.31, "mAP_50": 0.47 }
}
```

Per-class AP can live inside those dicts (`AP_per_class`) if the plugin computes it.

**Dependencies:** implement with `pycocotools` / torchvision `coco_eval` / your existing SBILab eval — kept inside the plugin, not the core runner.

---

## Detection: pruning head vs backbone (cheat sheet)

| Experiment intent | YAML approach |
|-------------------|---------------|
| Prune backbone only | `ignored_modules`: all head + neck-output convs you want fixed |
| Prune backbone + FPN neck | Ignore only `head.*` paths |
| Include head convs | Remove head paths from `ignored_modules`; set `ratio_by_module` on `head` |
| Freeze backbone while adapting head | `trainable_modules: [head, ...]` |

Use `python list_modules.py --config ...` to print conv paths for your detector before writing YAML.

---

## Run pipeline (order matters)

```mermaid
flowchart TD
  load[Load YAML + build model]
  adapt[Pre-prune adaptation on train]
  ck_adapt[checkpoint post_adapt]
  eval0[Eval val: before_prune - cls or det metrics]
  flops0[FLOPs + params]
  prune[Structured conv prune]
  ck_prune[checkpoint post_prune]
  eval1[Eval val: after_prune_pre_finetune]
  flops1[FLOPs + params]
  ft[Post-prune finetune on train]
  ck_ft[checkpoint post_finetune]
  eval2[Eval val: after_finetune]
  metrics[Custom metric plugins]
  json[Write results JSON unique path]

  load --> adapt --> ck_adapt --> eval0 --> flops0 --> prune --> ck_prune --> eval1 --> flops1 --> ft --> ck_ft --> eval2 --> metrics --> json
```

**Why adaptation comes first:** If the head was replaced (`num_classes`) or is untrained, pre-prune accuracy is meaningless until the model has been fit on your train set (with your `trainable_modules` freeze policy).

**Pre-adapt can be disabled** (`pre_adapt.enabled: false`) when loading a fully trained checkpoint on your dataset.

---

## Structured filter pruning (conv-only default)

### What you get

- Remove **whole output filters** from selected `Conv2d` layers.
- Linked layers updated automatically (DepGraph).
- Parameter count and FLOPs drop in a way that can speed up inference (especially after `round_to=8`).

### YAML knobs (the “easy” part)

```yaml
pruning:
  importance: importance.builtin_l1
  ratio: 0.3
  ratio_by_module:
    layer2: 0.2
    layer4: 0.5
  ignored_modules:
    - fc
    - layer4
  root_module_types: [Conv2d]   # default; only convs are prune roots
  iterative_steps: 2
  round_to: 8
```

- **`ignored_modules`** — these modules are never pruned (use for head, stem, fragile blocks).
- **`ratio_by_module`** — per-block sparsity (keys are module path strings, resolved like `layer2`).
- **`root_module_types: [Conv2d]`** — importance + pruning only target conv filter groups; Linear classifier not structurally dropped unless you explicitly add `Linear` and remove it from ignored list.

### Importance plugins

Only score **groups the pruner presents** (conv-rooted). Template:

```python
class MyImportance(tp.importance.Importance):
    def __call__(self, group) -> torch.Tensor:
        # len = number of channels in this group
        ...
```

Built-ins wrap Torch-Pruning (`GroupMagnitudeImportance`, etc.).

---

## Results JSON (v1 contents)

- **Metadata:** config path, stem, timestamp, device, seed, **`task`**
- **Model:** builder, weights, params before/after prune
- **FLOPs:** before prune, after prune (`torch_pruning.utils.count_ops_and_params`)
- **Pruning:** importance name/kwargs, ratios, ignored list, iterative_steps
- **`eval`** (task-specific), each stage: `before_prune`, `after_prune_pre_finetune`, `after_finetune`
  - **classification:** `top1`, `per_class`
  - **detection:** plugin outputs (e.g. `mAP`, `mAP_50`, optional `AP_per_class`)
- **Finetune:** pre-adapt + post-prune settings, losses
- **Checkpoints:** paths under `checkpoints/{stage}/{stem}…`
- **`custom_metrics`:** optional extra plugins (confusion matrix, latency, etc.)

---

## Directory layout

```
pruning_experimentation/
├── run.py
├── list_modules.py
├── requirements.txt
├── pruning_experimentation/     # package
│   ├── config.py
│   ├── registry.py
│   ├── model/resolve.py
│   ├── pruning/pruner.py
│   ├── train/adapt.py, finetune.py
│   ├── eval/
│   │   ├── run_eval.py          # dispatch by task
│   │   ├── classification.py
│   │   └── detection.py         # calls metrics plugins
│   ├── train/
│   │   ├── adapt.py, finetune.py
│   │   └── step.py              # cls CE vs plugin training_step
│   └── results/writer.py, flops.py
├── configs/
│   └── examples/
│       ├── resnet18_cls.yaml
│       └── detector_template.yaml
├── model_plugins/
│   └── template_detector.py
├── data_plugins/
├── importance/
├── metrics/
│   ├── template_metric.py
│   └── template_coco_map.py     # stub / reference
├── checkpoints/                 # gitignored
├── results/                     # gitignored
└── docs/MODULAR_RUNNER_PLAN.md
```

---

## Implementation phases

### Phase 1 — Core runner
- YAML load + validation (`task`, model, pruning, adapt, finetune)
- Model plugin registry + torchvision cls shortcut
- `resolve_module` + `list_modules`
- Freeze via `trainable_modules`
- Pre-adapt → eval → prune → eval → finetune → eval
- Conv-only `BasePruner` defaults
- Eval dispatch: classification built-in

### Phase 2 — Plugins & I/O
- `importance/template.py` + built-ins
- `data_plugins/template.py`
- `metrics/template_coco_map.py` + eval hook for detection
- `model_plugins/template_detector.py` + optional `training_step`
- Results writer (unique names) + checkpoint stages
- FLOPs/params

### Phase 3 — Examples & docs
- `configs/examples/resnet18_cls.yaml`
- `configs/examples/detector_template.yaml` (head in `ignored_modules` by default)
- README: layer names, backbone vs head pruning, detection metric plugins

### Phase 4 — Your experiments
- SBILab detector model plugin + real det dataloader
- Wire your existing mAP eval into `metrics/coco_map.py`
- Custom importance ablations on backbone vs neck

---

## Explicitly out of scope (v1)

- Unstructured / magnitude masking without channel removal
- Bundled OpenMMLab / Ultralytics trainers (wrap your `nn.Module` in a model plugin instead)
- **Bundled** COCO eval inside core (you implement `metrics.coco_map`; runner only orchestrates)
- Latency benchmarking (later script or metric plugin)

---

## CLI

```bash
python run.py --config configs/my_exp.yaml
python list_modules.py --config configs/my_exp.yaml
python run.py --config configs/my_exp.yaml --dry-run
```
