# Modular CNN Geometric Shapes

A comprehensive toolkit for generating synthetic geometric datasets, performing dynamic architecture experiments, and exploring Convolutional Neural Networks (CNNs) through a modular, refactored MVC (Model-View-Controller) GUI.

## Features
- **Dataset generator** (`generate_dataset.py`): create zipped image/label datasets with either random color palettes or a constrained pure RGB/black palette.
- **Training pipeline** (`train_model.py` & `run_experiment.py`): trains a small CNN (PyTorch) with configurable epochs, dropout, and batch size; saves checkpoints and accuracy plots.
- **GUI explorer** (`explore_main.py`): inspect dataset samples, predictions, activation maps, and kernel weights, now with per-image RGB readouts and kernel weight sums.
- **Dataset viewer** (`view_dataset.py`): lightweight Tkinter viewer for zipped datasets.
- **MVC Architecture**
The codebase is refactored into clear Model, View, and Controller packages for maintainability.
- **Dynamic Experiments**
Generate random architecture specifications and train models dynamically using architecture_sampler.py and dynamic_model_builder.py.
- **FC Layer Visualization**
A specialized renderer for Fully Connected layers, visualizing neurons, connections, and weights directly in the GUI.
- **Enhanced GUI**
Kernel & Activation Panels: Deeply inspect CNN filters.
- **RGB Kernel Viewer**
View kernels in color representations.
- **Interactive Navigation**
Filter images and navigate datasets via a dedicated controller.


## Requirements
- Python 3.12 (or compatible)
- Recommended: virtual environment (`python -m venv .venv`)
- Packages installed via `pip install -r requirements.txt` (generate manually: see Installed packages section below)

Installed packages currently used:
```
pillow
numpy
tqdm
matplotlib
torch
torchvision
```

## Quick Start

### 1. Set up the environment
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install pillow numpy tqdm matplotlib torch torchvision
```

### 2. Generate a dataset
```powershell
python generate_dataset.py
```
The script creates a timestamped folder like `DDMMYY` containing `images.zip`, `labels.zip`, and `shape_ids.txt`.

To use the pure-color palette:
```powershell
python - <<'PY'
from generate_dataset import generate_data
generate_data(num_images=40000, img_size=42, color_mode='pure')
PY
```

### 3. Run dynamic Experiments
Train models using the new experiment pipeline which supports dynamic architectures:
python experiments dynamic_run_experiment.py

This script utilizes architecture_sampler.py to generate model specs and dynamic_train_model.py to execute the training loop.


### 4. Explore with the GUI
Launch the main application entry point: python explore_main.py

Load Data: Select your dataset folder and trained .pth model.

Visualizations: CNN View: Inspect Feature Maps and RGB Kernels.

FC View: Switch to the Fully Connected view to see the NetworkDrawer visualization of weights and connections.


## Project Structure
```
explore_main.py #Main entry point the GUI application
dynamic_run_experiment.py #Main runner for dynamic experiments

core/utils/
    datasets.py #Dataset finding and loading utilities
    formatting.py #Text and number formatting helpers
    model.py #Base model definitions

core/experiments/
    architectura_sampler.py #Generates random model specifications
    dynamic_model_builder.py #Builds PyTorch models from specs
    dynamic_train_model.py #Training loop for dynamic models
    dynamic_runc_experiment.py #Main runner for dynamic experiments

gui/controllers/
    main_controller.py #Orchestrates the application state and updates visuals
    cnn_controller.py #Manages CNN visualization logic
    fc_controller.py #Manages Fully Connected layer logic
    dataset_controller.py #Handles dataset selection and model loading
    event_wiring.py #Binds UI events to controller actions

gui/services/
    dataset_service.py #Handles ZIP archive reading and image peeking
    model_loader.py #Loads models and collects layer metadata
    navigation_controller.py #Manages image navigation, filtering and history

gui/views/panels
    main_window.py #Main application window (application class)
    top_bar.py #Top navigation bar
    actiavtion_panel.py, kernel_panel.py #CNN specific visuals
    fc_view_panel.py #Container for the FC visualization
    detail_panel.py #Detail view of specific activations
    rgb_kernel_viewer.py #Visuaaalizer for RGB kernels

gui/views/panels/FC_layer
    network_drawer.py #Main drawing logic
    connection_renderer.py #Handles drawing weight connections
    layer_renderer.py #Handles drawing layers of neurons

gui/views/widgets
    feature_map_canvas.py #Canvas for drawing 2D feature maps
    channel_viewer.py #Viewer for individual channels
    grid_overlay.py #Helpers for drawing pixel grids
```

## Tips
- GUI requires a trained model and matching dataset folder. Ensure `shape_ids.txt` aligns with training dataset.
- Long training runs (e.g., 40 epochs on 40k images) can take ~25 minutes on CPU; consider GPU if available.
- Generated datasets and models are ignored by git (`.gitignore` excludes timestamped folders, `.zip`, `.pth`, accuracy plots, and `.venv`).

## License
MIT License
