# Pruning Experimentation

Structured **filter pruning** for PyTorch vision models: remove whole conv output channels (not individual weights), recover with fine-tuning, and log metrics at each stage. Built on [Torch-Pruning](https://github.com/VainF/Torch-Pruning) (DepGraph for coupled layers).

**Design doc:** [docs/MODULAR_RUNNER_PLAN.md](docs/MODULAR_RUNNER_PLAN.md)  
**Algorithms (pseudocode):** [docs/ALGORITHMS.md](docs/ALGORITHMS.md)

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

# Resume training from a checkpoint (model + optimizer)
python resume_train.py --config configs/examples/resnet18_cls.yaml \
  --checkpoint checkpoints/post_finetune/resnet18_cls.pt --epochs 10

# Plot one finished run (single round)
python plot_results.py results/resnet18_cls.json

# Multi-round trajectory in one JSON (auto sweep-style plots + trajectory extras)
python plot_results.py results/my_3round_run.json

# Sweep: compare importance metrics × prune ratios (2+ JSON files, or force with --sweep)
python plot_results.py results/simpsons/*.json --sweep --study-name simpsons_resnet18
python plot_results.py results/*.json --sweep --also-single
```

---

## Visualize results

After `run.py` finishes, open `results/{config_stem}.json`.

**Report (one file):** `python export_results.py results/{stem}.json` → `tables/{stem}_report.xlsx` (Summary + per-class sheets, labelled tables). Add `--format csv` for a single CSV. Class counts use `metadata.config_path` when `data_plugins.imagefolder` is configured.

**Plots:** `plot_results.py` (requires `matplotlib`).

### Single run → `figures/{stem}/`

| Output | Contents |
|--------|----------|
| `{stem}_per_class_drops.png` | **Main figure:** horizontal bars, sorted by harm — prune drop vs remaining drop after finetune |
| `{stem}_stages.png` | Overall top-1 at three pipeline stages |
| `{stem}_top1_drop.png` | Overall top-1 drop vs before prune |
| `{stem}_finetune_top1.png` | Val top-1 per epoch during finetune (if logged) |
| `{stem}_compute.png` | Parameters and FLOPs before vs after prune |

Single-run mode intentionally skips 1-column heatmaps (hard to read). Use sweep mode for class × ratio heatmaps.

`per_class` in JSON is stored as **percent (0–100)**; older runs with 0–1 fractions are scaled automatically when plotting.

### Multi-round trajectory (one JSON, `pruning.rounds` ≥ 2)

When a single results file contains `rounds[]` (linear cumulative prune targets in one experiment), `plot_results.py` **automatically** emits the same sweep PNGs as separate one-ratio runs, by expanding each round to a virtual point at `cumulative_pruning_ratio`. It also writes trajectory-specific plots under `figures/{stem}/trajectory/`:

| Output | Contents |
|--------|----------|
| `trajectory_top1_vs_ratio.png` | Top-1 at round start / after prune / after finetune vs cumulative ratio |
| `trajectory_top1_drop_vs_initial.png` | Overall top-1 drop vs baseline |
| `trajectory_top1_drop_vs_round_start.png` | Overall top-1 drop vs start of that round |
| `trajectory_*_heatmap.png` | Per-class drops (vs initial and vs round start) and after-ft accuracy |
| `trajectory_summary.csv` | Round table of top-1 and drops |

Each `rounds[i]` entry in JSON stores the same comparisons as a standalone sweep file: `metrics.top1`, `metrics.top1_drop`, `metrics.per_class_accuracy`, and `per_class_drop` (`after_prune_vs_initial`, `after_finetune_vs_initial`, `after_*_vs_round_start`).

### Sweep → `figures/{study_name}/`

Pass every result JSON for the study (grouped by `pruning.importance` and `pruning.ratio` inside each file):

| Output | Contents |
|--------|----------|
| `sweep_top1_vs_ratio.png` | Top-1 vs ratio, all importances, three pipeline stages |
| `sweep_top1_prune_drop_vs_ratio.png` | Top-1 lost immediately after prune |
| `sweep_class_drop_summary_vs_ratio.png` | Mean and worst-class prune drop vs ratio |
| `sweep_prune_drop_heatmap_{metric}.png` | Class × ratio drop right after prune |
| `sweep_post_ft_drop_heatmap_{metric}.png` | Class × ratio drop after finetune (vs before prune) |
| `sweep_after_ft_acc_heatmap_{metric}.png` | Absolute per-class acc after finetune |
| `sweep_net_delta_heatmap_{metric}.png` | Net per-class change after finetune |
| `sweep_prune_drop_diff_{metric}_vs_{ref}.png` | Extra prune drop vs a reference importance |
| `sweep_top1_vs_epoch.png` | Finetune val top-1 curves for every run |
| `sweep_summary.csv` | Table of top-1 and drop summaries |

Use `--reference-importance importance.builtin_l1` to pick the baseline for diff heatmaps.

---

## What one run does (pipeline)

Every full experiment follows the same order:

| Step | What happens | Controlled by |
|------|----------------|---------------|
| 1. Load | Parse YAML, build model, load weights | `model.*`, `model_plugins/` |
| 2. Pre-adapt | Optional train on **train** set (often head-only) | `pre_adapt.*` |
| 3. Eval | Validation metrics **before prune** | `task`, `eval.*`, `data.*` |
| 4. Measure | Params + FLOPs before prune | `model.example_input` |
| 5–8. Loop | For each `pruning.rounds`: **prune** → eval → **finetune** (if `finetune.enabled`) → eval | `pruning.rounds`, `pruning.ratio` (total), `finetune.enabled` |
| 9. Save | JSON under `results/` (`rounds[]` + legacy eval keys), checkpoints | config filename stem |

`pruning.ratio` is the **total** fraction of original channels to remove, reached in `rounds` equal linear steps (e.g. `ratio: 0.3`, `rounds: 3` → 10% of original width per round). Each round is one prune pass; use `finetune.enabled` to train between rounds.

**Why pre-adapt exists:** If you change `num_classes` or use a fresh head, evaluating before any training is meaningless. Pre-adapt fits the head (or chosen modules) on your data **before** the first reported metric.

**Checkpoints** (if `output.save_checkpoints: true`):

- `checkpoints/post_adapt/{stem}.pt`
- `checkpoints/post_prune_r{k}/{stem}.pt` (model only; new optimizer after each prune)
- `checkpoints/post_finetune_r{k}/{stem}.pt` (model + optimizer for resume **within** that finetune block)
- Legacy aliases `post_prune/` and `post_finetune/` point at the **last** round

Each `.pt` file includes **`model_object`** (full pruned `nn.Module`), **`architecture`** (per-tensor shapes), and a sidecar **`{stem}.pt.architecture.json`** for quick inspection. Use these for inference — do not replay the prune schedule.

```bash
python infer.py --config configs/simpsons/resnet_prune_1.yaml \\
  --checkpoint checkpoints/post_finetune_r7/resnet_prune_1.pt
```

**Live monitoring** (default `output.live_results: true`): `results/{stem}.json` is rewritten after each milestone (baseline, after each prune, after each finetune) and optionally after every training epoch (`flush_each_epoch: true`). `metadata.status` is `running` until the run finishes (`complete`). Ctrl+C saves `interrupted` partial results.

**TensorBoard** (default `output.tensorboard.enabled: true`):

```bash
tensorboard --logdir runs/resnet_prune_1
# log_dir in YAML is a parent; each run writes to {log_dir}/{config_stem}/
```

**Scalars (one curve per tag across prune rounds):** `eval/after_prune/top1`, `eval/after_finetune/top1`, `model/after_prune/params`, etc. (x-axis = cumulative prune step). **Per-epoch finetune:** `finetune/train_loss`, `finetune/val_loss`, `finetune/val_top1` (x-axis = round×10000 + epoch). Refresh TensorBoard or enable auto-reload to see live points during training.

Set `output.overwrite_results: false` to fall back to suffixed JSON names (`stem_001.json`) when the file already exists. Checkpoints still use suffixes when colliding.

---

## Repository layout

The **git repo** is named `pruning_experimentation/`. The **Python package** inside it is `prune_runner/` (avoids `pruning_experimentation/pruning_experimentation/` confusion).

| Path | You edit? | Purpose |
|------|-----------|---------|
| `configs/` | **Yes** | One YAML file per experiment (main lever) |
| `importance/` | **Yes** | Importance metrics for ranking filters |
| `data_plugins/` | **Yes** | Train/val `DataLoader`s |
| `model_plugins/` | **Yes** | Custom models (detection, your architectures) |
| `metrics/` | **Yes** | Detection mAP / extra eval hooks |
| `prune_runner/` | Rarely | Core Python package (pipeline, prune, eval) |
| `run.py` | No | CLI entrypoint |
| `plot_results.py` | No | Plot `results/*.json` → `figures/` |
| `export_results.py` | No | Export `results/*.json` → one `tables/<stem>_report.xlsx` (or `.csv`) |
| `list_modules.py` | No | List prunable layer names |
| `results/` | Auto | Experiment JSON (gitignored) |
| `figures/` | Auto | Plots from `plot_results.py` (gitignored) |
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
| `weight_decay` | `0.0001` | L2 regularization (AdamW / SGD) |
| `grad_clip` | `1.0` or `null` | Max grad norm; `null` disables clipping |
| `validate_each_epoch` | `false` | Log val metrics every epoch (even without early stopping) |
| `early_stopping` | see below | Stop training when monitored metric stops improving |
| `lr_scheduler` | see below | Optional LR schedule during this stage |
| `trainable_modules` | `[fc]` | **Whitelist:** only these module paths get `requires_grad=True`; everything else frozen |

**`early_stopping` (under `pre_adapt` or `finetune`):**

| Key | Example | What it does |
|-----|---------|----------------|
| `enabled` | `true` | Run validation each epoch and maybe stop early |
| `patience` | `5` | Epochs without improvement before stop |
| `monitor` | `val_top1` | Metric to watch: `val_top1` / `top1`, `val_loss` (classification), `train_loss`, or any key returned by detection metric plugins (e.g. `mAP`) |
| `mode` | `max` | `max` for accuracy/mAP, `min` for loss (`val_loss`, `train_loss`) |
| `min_delta` | `0.1` | Minimum change to count as improvement |
| `restore_best_weights` | `true` | After train (early or full epochs), reload **model weights** from the best epoch on `monitor` before post-train eval and `.pt` save |

**Checkpoint caveat (early stopping):** With `restore_best_weights: true`, saved `post_finetune` / `post_adapt` files contain **best-epoch weights** but **optimizer state from the last epoch** trained. That is fine for eval and for the next prune round (new optimizer). It can be a poor match if you **`resume_train.py`** from that file expecting a consistent weights+optimizer pair at `best_epoch`. See `docs/ALGORITHMS.md` (limitation section).

**`lr_scheduler` (under `pre_adapt` or `finetune`):**

| Key | Example | What it does |
|-----|---------|----------------|
| `enabled` | `true` | Enable scheduler |
| `name` | `cosine` | Currently only `cosine` (CosineAnnealingLR over `epochs`) |
| `min_lr` | `1e-6` | Floor LR for cosine schedule |

**Example — finetune with early stopping:**

```yaml
finetune:
  epochs: 50
  lr: 0.001
  optimizer: adamw
  early_stopping:
    enabled: true
    patience: 5
    monitor: val_loss
    mode: min
    min_delta: 0.001
    restore_best_weights: true
```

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
| `rounds` | `1` | Prune→finetune cycles; `ratio` is **total** target removed (linear slices of original width) |
| `round_to` | `8` | Snap **remaining** channels to a multiple of 8 (can shift actual sparsity vs `ratio`); omit or `null` to disable |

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

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | If `true`, run `finetune` after **each** prune round (same hyperparams every round) |

Same training keys as `pre_adapt` (`epochs`, `lr`, `optimizer`, …), except there is no `trainable_modules` — **all parameters are trainable**. A **new optimizer** is created after every prune (shapes change); checkpoints from a previous round’s `post_finetune` are for resume only **before** the next prune.

See the **`pre_adapt`** section above for `early_stopping` and `lr_scheduler` details.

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
| `live_results` | `true` | Incrementally write `results/{stem}.json` during the run |
| `flush_each_epoch` | `true` | Also flush JSON after each train epoch (finetune / pre_adapt) |
| `tensorboard.enabled` | `true` | Log scalars under `runs/{stem}/` (or `tensorboard.log_dir`) |

---

## Checkpoints and resuming training

Each checkpoint (`.pt`) contains:

| Field | Description |
|-------|-------------|
| `model` | `state_dict` (backward compatible) |
| `model_object` | Full pruned module — **use for inference / exact reload** |
| `architecture` | Param count + `state_dict_shapes` metadata |
| `optimizer` | `state_dict` (when saved after a training stage) |
| `epoch` | Last / best epoch index |
| `stage` | e.g. `post_adapt`, `post_finetune` |
| `train_stats` | Loss history, early-stopping info (when applicable) |

Sidecar: `{stem}.pt.architecture.json` — same shape summary, human-readable.

| Stage | Optimizer saved? | Notes |
|-------|------------------|-------|
| `post_adapt` | Yes | Resume pre-adapt or use weights for later stages |
| `post_prune` | **No** | Structural prune changes parameter shapes — start a **new** optimizer for finetune |
| `post_finetune` | Yes | Resume / extend training; see early-stopping weights vs optimizer caveat above |

**Resume / extend training:**

```bash
python resume_train.py \
  --config configs/examples/resnet18_cls.yaml \
  --checkpoint checkpoints/post_finetune/resnet18_cls.pt \
  --epochs 10 \
  --section finetune
```

Loads model + optimizer, runs more epochs (respects `early_stopping` in config if enabled), saves under `checkpoints/resumed_finetune/`.

**Load manually in Python:**

```python
from prune_runner.train.checkpoint import load_model_from_checkpoint

model, payload = load_model_from_checkpoint(
    "checkpoints/post_finetune_r7/resnet_prune_1.pt",
    device="cuda",
)
# payload["architecture"]["state_dict_shapes"]  # inspect pruned shapes
```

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
| Gradual prune + recovery | YAML `pruning.rounds` + `finetune.enabled` |
| New dataset | New `data_plugins/*.py`, set `data.plugin` |
| My own model / detector | New `model_plugins/*.py`, set `model.builder` |
| Detection mAP | Implement `metrics/*.py`, list under `eval.metrics` |
| Detector training loss | `training_step` in model plugin module |
| Fit new head before metrics | YAML `pre_adapt` + `trainable_modules` |
| Skip pre-adapt (already trained) | `pre_adapt.enabled: false` |
| More/fewer recovery epochs | YAML `finetune.epochs` |
| Early stopping on val loss / accuracy | YAML `finetune.early_stopping` (restores best weights by default) |
| Cosine LR during finetune | YAML `finetune.lr_scheduler` |
| Resume after stopping early | `python resume_train.py --checkpoint ...` |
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
