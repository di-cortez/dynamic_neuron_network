# Repository Notes

## What this repo is
- Toolkit for generating synthetic geometric-shape datasets, sampling dynamic CNN architectures, training them, and exploring results via a Tkinter GUI (MVC-structured).
- Dataset generator draws rectangle/ellipse/triangle/rhombus/star/crescent into zipped archives with random or pure RGB/black palettes.
- Training pipeline samples a fresh architecture each run, trains a `DynamicCNN`, and saves checkpoints plus a JSON summary describing dataset, train params, and architecture.
- Explorer GUI loads a dataset + model to inspect predictions, activations, kernels, fully connected weights, and per-image RGB breakdowns.

## Environment & commands
- Python 3.12 with venv: `python -m venv .venv` then `.\\.venv\\Scripts\\Activate.ps1`; install with `pip install -r requirements.txt` (torch/torchvision, pillow, numpy, tqdm, matplotlib). `python gpu_check.py` to probe CUDA.
- Generate data: `python pipeline/generate_dataset.py` (default 20k imgs, 30x30, random colors). Timestamps use `yymmdd_HHMM` under `trained_models/`. For pure palette call `generate_data(..., color_mode="pure")`.
- Train dynamic runs: `python train_pipeline.py [--mode random|file|all] [--params-file ...] [--resume] [--checkpoint ...]`. Defaults in `pipeline/default_run_params.txt`; progress/state in `pipeline/present_run_params.txt`. Outputs include dataset zips, `class_map.json` (copied/created), checkpoints (`best_model.pth`, `model.pth`, `checkpoint_*.pth`), and `summary.txt`.
- Architecture search space: `pipeline/architecture_sampler.py` (depth, widths, norm, pooling, FC layers/hiddens/dropout). Model construction in `pipeline/model_builder.py`.
- GUI entrypoint: `python explore_main.py`. Select dataset (`images.zip`/`labels.zip` expected) and a `.pth`; use the Refresh button beside the dataset dropdown to rescan new runs without restarting; browse/filter images, view predictions/activations/kernels, FC visualization, RGB stats.

## Project map
- Root: `train_pipeline.py` is the CLI front door; `pipeline/run_manager.py` orchestrates multi-run flows (defaults/state, summaries).
- `pipeline/`: `generate_dataset.py`, `shapes.py`, `load_dataset.py`, `architecture_sampler.py`, `model_builder.py` (`DynamicCNN`), `train_model.py` (logging, checkpoints), `utils.py`.
- `core/utils/`: dataset discovery (`find_datasets`, `find_models_in_dataset`, `load_class_map`), formatting helpers, model layer introspection for GUI.
- `gui/`: controllers (dataset/model loading, CNN/FC visuals, navigation), services (archives, model load), views/panels/widgets, shared `state.py`.
- Artifacts live in `trained_models/` (timestamped folders). `.gitignore` excludes `.zip`, `.pth`, plots, and `.venv`.

## Conventions & expectations
- Follow PEP 8; keep utilities small and typed where practical. Use concise inline comments for non-obvious GUI or model plumbing.
- No automated tests; sanity check by generating a small dataset and running `train_pipeline.py` end-to-end. Capture screenshots for GUI changes when possible.
- Avoid committing artifacts (`trained_models`, zips, checkpoints). Use imperative commit messages when applicable.
