# Modular CNN Geometric Shapes

A toolkit for generating synthetic geometric datasets, sampling/ training dynamic CNN architectures, and exploring models via a Tkinter GUI (MVC-style).

## Features
- **Dataset generator** (`pipeline/generate_dataset.py`): create zipped RGB datasets (random or pure palettes) with `images.zip`, `labels.zip`, `shape_ids.txt`. Timestamp format: `yymmdd_HHMM` under `trained_models/`.
- **Training pipeline** (`train_pipeline.py` → `pipeline/run_manager.py`/`train_model.py`): orchestrates data prep (or reuse), dynamic architecture sampling, training, checkpoints, and JSON summaries.
- **Run metadata**: each run appends to `summary.txt` (`dataset`, `train_params`, `cnn_arch`, `fcnn_arch`, `training` including paths, runtime, accuracy, checkpoint info).
- **GUI explorer** (`explore_main.py`): load dataset + model, browse images, predictions, activations, kernels, FC visualization; per-image RGB stats; refresh button to rescan new datasets/models without restarting.
- **Dynamic architecture space** (`pipeline/architecture_sampler.py`, `pipeline/model_builder.py`): randomized CNN/FC specs per run.
- **Utilities**: dataset/model discovery (`core/utils/datasets.py`), GPU probe (`gpu_check.py`).

## Requirements
- Python 3.12 (or compatible)
- Virtual env recommended: `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1`
- Install deps: `pip install -r requirements.txt` (torch/torchvision, pillow, numpy, tqdm, matplotlib)

## Quick Start

### 1) Environment
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```
Check GPU visibility (optional):
```powershell
python gpu_check.py
```

### 2) Generate a dataset
```powershell
python pipeline/generate_dataset.py
```
Creates `trained_models/<yymmdd_HHMM>/` with `images.zip`, `labels.zip`, `shape_ids.txt`, `class_map.json` (auto if missing). Use `color_mode="pure"` for pure RGB/black palette (see `generate_data` function).

### 3) Train (dynamic experiments)
```powershell
python train_pipeline.py \
  [--mode random|file|all] \
  [--params-file path/to/params.json] \
  [--resume] \
  [--checkpoint path/to/checkpoint.pth]
```
- Defaults live in `pipeline/default_run_params.txt`; progress is tracked in `pipeline/present_run_params.txt` for resume.
- Each run writes checkpoints (`best_model.pth`, `model.pth`, periodic `checkpoint_*.pth`) and `summary.txt` under the dataset/run folder.
- Logs show device, dataset/train config, architecture, and per-epoch best validation updates.

### 4) Explore with the GUI
```powershell
python explore_main.py
```
- Select dataset/model; use **Refresh** (circular arrow button) to rescan newly trained runs.
- CNN view: navigate images, see activations/kernels and RGB stats. FC view: visualize fully connected layers.
- Detail and channel panels auto-update; grids optional via checkboxes.

## Project Structure (high level)
```
train_pipeline.py          # CLI entrypoint delegating to run_manager
pipeline/
  run_manager.py           # orchestrates runs, defaults/state files, summary
  train_model.py           # training loop + logging/checkpoints
  generate_dataset.py      # data synthesis
  architecture_sampler.py  # random arch specs
  model_builder.py         # DynamicCNN construction
  load_dataset.py, shapes.py, utils.py

explore_main.py            # GUI entrypoint
gui/
  controllers/             # event wiring, dataset/model loading, CNN/FC control
  services/                # dataset zip access, model loading
  views/                   # Tkinter frames/panels/widgets (CNN/FC visuals)
  state.py                 # shared UI state

core/utils/                # dataset discovery, formatting helpers, model introspection
gpu_check.py               # quick CUDA probe
trained_models/            # generated datasets/models (git-ignored)
```

## Tips
- Keep dataset folder contents together (`images.zip`, `labels.zip`, `shape_ids.txt`, `class_map.json`, checkpoints).
- GUI needs matching dataset/model; use Refresh after new training runs.
- Long CPU runs are slower; use GPU if available. Check timestamped folders for latest outputs.

## License
MIT License
