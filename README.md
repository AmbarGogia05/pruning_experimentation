# Pruning Experimentation

Structured **filter pruning** for PyTorch vision models: remove whole conv output channels (not individual weights), recover with fine-tuning, and log metrics at each stage. Built on [Torch-Pruning](https://github.com/VainF/Torch-Pruning) (DepGraph for coupled layers).

**Design doc:** [docs/MODULAR_RUNNER_PLAN.md](docs/MODULAR_RUNNER_PLAN.md)

---

## Quick start

```bash
cd ~/dev/SBILab/pruning_experimentation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prepare data (classification example uses ImageFolder):

```
data/dataset/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
```

Run:

```bash
python run.py --config configs/examples/resnet18_cls.yaml
```

Helper commands:

```bash
# Build model from YAML only (no data, prune, or results file)
python run.py --config configs/examples/resnet18_cls.yaml --dry-run

# Print module paths you can put in ignored_modules / ratio_by_module
python list_modules.py --config configs/examples/resnet18_cls.yaml
python list_modules.py --config configs/examples/resnet18_cls.yaml --types Conv2d
```

---

## What one run does (pipeline)

Every full experiment follows the same order:

| Step | What happens | Controlled by |
|------|----------------|---------------|
| 1. Load | Parse YAML, build model, load weights | `model.*`, `model_plugins/` |
| 2. Pre-adapt | Optional train on **train** set (often head-only) | `pre_adapt.*` |
| 3. Eval | Validation metrics **before prune** | `task`, `eval.*`, `data.*` |
| 4. Measure | Params + FLOPs before prune | `model.example_input` |
| 5. Prune | Structured conv filter removal | `pruning.*`, `importance/` |
| 6. Eval | Validation metrics **after prune, before recovery finetune** | same as step 3 |
| 7. Finetune | Train on **train** set to recover accuracy | `finetune.*` |
| 8. Eval | Validation metrics **after finetune** | same as step 3 |
| 9. Save | JSON under `results/`, checkpoints under `checkpoints/` | config filename stem |

**Why pre-adapt exists:** If you change `num_classes` or use a fresh head, evaluating before any training is meaningless. Pre-adapt fits the head (or chosen modules) on your data **before** the first reported metric.

**Checkpoints** (if `output.save_checkpoints: true`):

- `checkpoints/post_adapt/{stem}.pt`
- `checkpoints/post_prune/{stem}.pt`
- `checkpoints/post_finetune/{stem}.pt`

If a file already exists, a suffix is added (`_001`, `_002`, …) — same rule for `results/{stem}.json`.

---

## Repository layout

| Path | You edit? | Purpose |
|------|-----------|---------|
| `configs/` | **Yes** | One YAML file per experiment (main lever) |
| `importance/` | **Yes** | Importance metrics for ranking filters |
| `data_plugins/` | **Yes** | Train/val `DataLoader`s |
| `model_plugins/` | **Yes** | Custom models (detection, your architectures) |
| `metrics/` | **Yes** | Detection mAP / extra eval hooks |
| `pruning_experimentation/` | Rarely | Core runner (pipeline, prune, eval) |
| `run.py` | No | CLI entrypoint |
| `list_modules.py` | No | List prunable layer names |
| `results/` | Auto | Experiment JSON (gitignored) |
| `checkpoints/` | Auto | Weights snapshots (gitignored) |
| `data/dataset/` | **Yes** | Local images for examples |

---

## The main lever: experiment YAML

Copy an example from `configs/examples/` and edit. The **results filename** is derived from the config filename (e.g. `configs/my_exp.yaml` → `results/my_exp.json`).

### Top level

| Key | Values | What it does |
|-----|--------|----------------|
| `task` | `classification`, `detection`, `segmentation` | Chooses built-in eval path; detection/seg need metric plugins |

---

### `run:` — reproducibility and device

| Key | Example | What it does |
|-----|---------|----------------|
| `seed` | `42` | `torch` / `random` seed |
| `device` | `auto`, `mps`, `cuda`, `cpu` | `auto` = CUDA if available, else MPS, else CPU |

---

### `model:` — architecture and weights

| Key | Example | What it does |
|-----|---------|----------------|
| `builder` | `torchvision.resnet18` | Model source (see below) |
| `weights` | `IMAGENET1K_V1` or `null` | Torchvision pretrained enum name (see `torchvision.models` weights) |
| `num_classes` | `10` or `null` | If set, replaces classifier (`fc` / last linear) **before** training |
| `example_input.shape` | `[1, 3, 224, 224]` | Dummy input for DepGraph tracing and FLOPs (must match model input) |

**`builder` options:**

1. **Torchvision** — `torchvision.<name>` (e.g. `torchvision.resnet50`, `torchvision.mobilenet_v3_small`).
2. **Custom plugin** — Python module path, e.g. `model_plugins.my_detector`. Must define `build_model(cfg, device)` (see `model_plugins/template_detector.py`).

**Custom checkpoint paths:** Not handled for torchvision builders yet — load weights inside your `model_plugins` `build_model`.

**`example_input`:** Required for pruning. Wrong shape → trace errors or wrong graph. Custom plugins may return their own `example_inputs` from `build_model` (overrides YAML).

---

### `data:` — dataset (plugin)

| Key | Example | What it does |
|-----|---------|----------------|
| `plugin` | `data_plugins.imagefolder` | **Required.** Python module with `get_dataloaders(cfg)` |
| `root` | `data/dataset` | Dataset root (plugin-specific) |
| `train_dir` / `val_dir` | `train`, `val` | Subfolders for ImageFolder plugin |
| `batch_size` | `32` | Batch size |
| `num_workers` | `0` | DataLoader workers (`0` is safest on macOS MPS) |
| `image_size` | `224` | Resize for ImageFolder plugin |

**To use your own dataset:** Copy `data_plugins/template_dataloader.py` → `data_plugins/my_data.py`, implement `get_dataloaders(cfg)` returning `(train_loader, val_loader, meta)`.

`meta` should include `num_classes` when possible (used for per-class accuracy).

---

### `pre_adapt:` — train before any reported eval

| Key | Example | What it does |
|-----|---------|----------------|
| `enabled` | `true` / `false` | Skip entire pre-adapt stage if `false` (use when checkpoint is already trained on your data) |
| `epochs` | `5` | Training epochs on **train** loader |
| `lr` | `0.001` | Learning rate |
| `optimizer` | `adamw`, `sgd` | Optimizer |
| `trainable_modules` | `[fc]` | **Whitelist:** only these module paths get `requires_grad=True`; everything else frozen |

**Common patterns:**

- New head, frozen backbone: `trainable_modules: [fc]`
- Full model adapt: `trainable_modules: []` with `enabled: true` → all parameters train (empty list triggers train-all in code)

Use `list_modules.py` to find valid path strings (e.g. `layer4`, `layer3.0.conv1`).

---

### `pruning:` — structured filter removal

| Key | Example | What it does |
|-----|---------|----------------|
| `importance` | `importance.builtin_l1` | Plugin module path; ranks which filters to drop |
| `importance_kwargs` | `{p: 1}` | Passed to importance `build()` |
| `ratio` | `0.3` | Default fraction of channels to remove (0.3 ≈ 30% pruned) |
| `ratio_by_module` | `{layer2: 0.2, layer4: 0.5}` | Per-module overrides (keys are **path strings**) |
| `ignored_modules` | `[fc, layer1]` | Module paths **never** pruned |
| `root_module_types` | `[Conv2d]` | Only these layer types are prune roots (default: conv filters only) |
| `iterative_steps` | `2` | Number of prune steps (e.g. 2×15% instead of one 30% cut) |
| `round_to` | `8` | Round channel counts to multiple of 8 (better for GPU kernels) |

**Built-in importance plugins:**

| Plugin | Meaning |
|--------|---------|
| `importance.builtin_l1` | L1 magnitude per filter group (`importance_kwargs.p`, default 1) |
| `importance.builtin_l2` | L2 magnitude (`p: 2`) |
| `importance.template` | Copy and implement your own |

**Custom importance:** Copy `importance/template.py`, implement `__call__(self, group) -> 1D tensor`, expose `build(cfg)`. Reference in YAML as `importance.my_metric`.

**Layer selection cheat sheet (classification):**

| Goal | YAML change |
|------|-------------|
| Don’t touch classifier | `ignored_modules: [fc]` |
| Prune only middle stages | `ignored_modules: [conv1, layer1, layer4, fc]` + set `ratio_by_module` on `layer2`, `layer3` |
| Aggressive on late stages | `ratio_by_module: {layer4: 0.5}` |
| Light global prune | `ratio: 0.1`, empty `ratio_by_module` |

**Detection:** Head blocks are usually conv layers too — exclude them by name, e.g. `ignored_modules: [head]`. Prune backbone/neck only unless you intentionally remove head paths from `ignored_modules`.

---

### `finetune:` — recovery after pruning

| Key | Example | What it does |
|-----|---------|----------------|
| `epochs` | `5` | Epochs on **train** loader after prune |
| `lr` | `0.001` | Learning rate |
| `optimizer` | `adamw`, `sgd` | Optimizer |

All parameters are trainable during this stage (full fine-tune). For partial finetune, that would require a code change today — pre-adapt is where partial freezing is supported.

---

### `eval:` — metrics

| Key | Task | What it does |
|-----|------|----------------|
| (built-in) | `classification` | Top-1 + per-class accuracy on val loader (always) |
| `metrics` | `detection`, `segmentation` | **Required** list of plugins, e.g. `[metrics.template_coco_map]` |
| `custom_metrics` | any | Extra plugins; merged into `custom_metrics` in JSON |

**Detection:** Implement `compute(model, val_loader, device, cfg) -> dict` in `metrics/` (see `metrics/template_coco_map.py`).

---

### `output:` — artifacts

| Key | Example | What it does |
|-----|---------|----------------|
| `save_checkpoints` | `true` | Write `.pt` files under `checkpoints/<stage>/` |

---

## Results JSON (what gets logged)

Written to `results/<config_stem>.json` (unique suffix if collision).

| Section | Contents |
|---------|----------|
| `metadata` | Config path, stem, task, device, seed, timestamp |
| `model` | `params_before`, `params_after` |
| `compute` | `flops`, `params` before and after prune |
| `eval` | `before_prune`, `after_prune_pre_finetune`, `after_finetune` |
| `finetune` | `pre_adapt` and `post_prune` train losses |
| `pruning` | Copy of pruning config used |
| `checkpoints` | Paths to saved `.pt` files |
| `custom_metrics` | Output from `eval.custom_metrics` plugins |

**Classification `eval` entries:** `top1`, `per_class` (dict class index → accuracy).

**Detection `eval` entries:** Whatever your `eval.metrics` plugins return (e.g. `mAP`, `mAP_50`).

---

## Customization map (“I want to change X” → edit Y)

| I want to… | Where to change |
|------------|-----------------|
| Try a different sparsity | YAML `pruning.ratio` or `pruning.ratio_by_module` |
| Compare L1 vs L2 importance | YAML `pruning.importance` → `builtin_l1` / `builtin_l2` |
| New importance method | New file in `importance/`, reference in YAML |
| Don’t prune the head / certain blocks | YAML `pruning.ignored_modules` (use `list_modules.py`) |
| Different prune rate per stage | YAML `pruning.ratio_by_module` |
| One-shot vs gradual prune | YAML `pruning.iterative_steps` (`1` = one-shot) |
| New dataset | New `data_plugins/*.py`, set `data.plugin` |
| My own model / detector | New `model_plugins/*.py`, set `model.builder` |
| Detection mAP | Implement `metrics/*.py`, list under `eval.metrics` |
| Detector training loss | `training_step` in model plugin module |
| Fit new head before metrics | YAML `pre_adapt` + `trainable_modules` |
| Skip pre-adapt (already trained) | `pre_adapt.enabled: false` |
| More/fewer recovery epochs | YAML `finetune.epochs` |
| Another torchvision model | YAML `model.builder` + `model.weights` |
| Different input resolution | YAML `model.example_input.shape` + `data.image_size` |
| Reproducibility | YAML `run.seed` |
| Force MPS on Mac | YAML `run.device: mps` |

---

## Classification vs detection

### Classification (`task: classification`)

- Example: `configs/examples/resnet18_cls.yaml`
- Model: `torchvision.*` or plugin
- Data: `data_plugins.imagefolder` (or custom)
- Eval: automatic top-1 + per-class
- Typical prune policy: `ignored_modules: [fc]`, prune conv backbone

### Detection (`task: detection`)

- Example skeleton: `configs/examples/detector_template.yaml`
- Model: **`model_plugins/` required**
- Data: **custom `data_plugins/` required**
- Eval: **`eval.metrics` plugins required** (stub in `metrics/template_coco_map.py`)
- Optional `training_step(model, batch, device)` in model plugin for detection loss
- Typical prune policy: `ignored_modules` lists head modules; prune backbone/neck convs

---

## Plugin contracts (minimal)

### Data — `data_plugins/my_data.py`

```python
def get_dataloaders(cfg):
    # cfg.section("data") has YAML keys under data:
    return train_loader, val_loader, {"num_classes": N}
```

### Model — `model_plugins/my_model.py`

```python
def build_model(cfg, device):
    return ModelBuildResult(model=..., example_inputs=tensor, num_classes=N)

def training_step(model, batch, device):  # optional, needed for detection
    return loss_tensor
```

### Importance — `importance/my_metric.py`

```python
def build(cfg):
    return MyImportance()
```

### Metrics — `metrics/my_map.py`

```python
def compute(model, val_loader, device, cfg):
    return {"mAP": 0.0, ...}
```

---

## Example experiment workflows

**1. New classification prune study**

1. Copy `configs/examples/resnet18_cls.yaml` → `configs/my_study.yaml`
2. Set `data.root` to your dataset
3. Run `list_modules.py --config configs/my_study.yaml`
4. Adjust `ignored_modules` / `ratio_by_module`
5. Swap `pruning.importance` between runs
6. `python run.py --config configs/my_study.yaml`

**2. Ablate importance metrics (same data, same layers)**

Duplicate config, only change:

```yaml
pruning:
  importance: importance.builtin_l2
```

**3. Backbone-only prune**

```yaml
pruning:
  ratio: 0.4
  ignored_modules:
    - fc
    - layer4
```

**4. Bring up a custom detector**

1. Copy `model_plugins/template_detector.py`
2. Copy `data_plugins/template_dataloader.py`
3. Implement `metrics/template_coco_map.py` (or your eval)
4. Copy `configs/examples/detector_template.yaml`
5. `list_modules.py` → fill `ignored_modules` with head paths

---

## Dry run

`--dry-run` loads config, builds the model, prints device/task, and exits. Use it to verify:

- YAML syntax and plugin import paths
- Torchvision builder + weights
- Custom `build_model` runs without dataset on disk

It does **not** validate `ignored_modules` paths (use `list_modules.py`).

---

## Dependencies

See `requirements.txt`: `torch`, `torchvision`, `torch-pruning`, `PyYAML`, `tqdm`.

---

## Troubleshooting

| Problem | Likely fix |
|---------|------------|
| `data.root is required` | Set `data.root` or implement custom data plugin |
| `Training directory not found` | Create `train/` and `val/` under `data.root` |
| `Model has no submodule 'layerX'` | Typo in path; run `list_modules.py` |
| `task=detection requires eval.metrics` | Add metric plugins under `eval.metrics` |
| MPS OOM / slow | Lower `batch_size`, smaller model, or `run.device: cpu` |
| Pruning trace error | Fix `model.example_input.shape` to match real forward |
| Head wrong size | Set `model.num_classes` or build correct head in model plugin |

---

## Further reading

- [docs/MODULAR_RUNNER_PLAN.md](docs/MODULAR_RUNNER_PLAN.md) — architecture and design decisions
- [Torch-Pruning](https://github.com/VainF/Torch-Pruning) — DepGraph and pruner behavior
- [data/README.md](data/README.md) — dataset folder layout
