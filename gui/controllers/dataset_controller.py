from __future__ import annotations

import os
from tkinter import messagebox
import torch
from collections import defaultdict, Counter

from core.utils import find_datasets, find_models_in_dataset, load_class_map
from gui.services import dataset_service, model_loader
from gui.controllers import main_controller
from gui.controllers.navigation_controller import enable_controls, update_image_filter
from pipeline.model_builder import DynamicCNN


def _build_model_display_map(models_found, dataset_path):
    """Return a mapping display_name -> full_path; disambiguate duplicates."""
    counts = Counter(os.path.basename(p) for p in models_found)
    mapping = {}
    for full_path in models_found:
        base = os.path.basename(full_path)
        if counts[base] == 1:
            display = base
        else:
            rel = os.path.relpath(full_path, dataset_path)
            display = rel.replace("\\", "/")
        mapping[display] = full_path
    return mapping

def on_dataset_selected(app, event=None) -> None:
    dataset_path = app.dataset_selector.get()
    if not dataset_path:
        return

    state = app.state
    state.reset_dataset()
    state.reset_model()

    app.model_selector.set("")
    app.layer_selector.set("")

    try:
        models_found = find_models_in_dataset(dataset_path)
        model_map = _build_model_display_map(models_found, dataset_path)
        app.model_path_map = model_map  # attach mapping for later lookup
        display_models = list(model_map.keys())
        app.model_selector["values"] = display_models
        if display_models:
            app.model_selector.set(display_models[0])
            load_model_and_data(app)
        else:
            app.status_var.set(f"Dataset selected, but no model (.pth) found in '{dataset_path}'.")
            enable_controls(app, False)
    except Exception as exc:  # pylint: disable=broad-except
        messagebox.showerror("Error", f"Could not process dataset directory: {exc}")

def load_model_and_data(app) -> None:
    dataset_path = app.dataset_selector.get()
    model_display = app.model_selector.get()
    if not dataset_path or not model_display:
        enable_controls(app, False)
        return
    model_path = getattr(app, "model_path_map", {}).get(model_display, model_display)

    state = app.state

    try:
        state.reset_dataset()
        images_zip, labels_zip, filenames = dataset_service.open_archives(dataset_path)
        state.images_zip = images_zip
        state.labels_zip = labels_zip
        state.file_names = filenames
        state.class_map = load_class_map(dataset_path)

        if not state.file_names:
            raise RuntimeError("No PNG images found inside images.zip")

        # --- NEW: Build the shape-to-indices map ---
        state.shape_to_indices = defaultdict(list)
        for i, filename in enumerate(state.file_names):
            label_path = filename.replace(".png", ".txt")
            try:
                label_id = int(state.labels_zip.read(label_path).decode("utf-8").strip())
                shape_name = state.class_map.get(label_id)
                if shape_name:
                    state.shape_to_indices[shape_name].append(i)
            except (KeyError, ValueError):
                # Ignore images with missing or corrupt labels
                continue

        img_size = dataset_service.peek_image_size(state.images_zip, state.file_names[0])
        num_classes = len(state.class_map)

        state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=state.device)
        
        # Check if it's the new checkpoint format
        if DynamicCNN and 'arch_spec' in checkpoint and 'model_state_dict' in checkpoint:
            arch_spec = checkpoint['arch_spec']
            
            # Get size info from checkpoint, fall back to peeked values
            spec_img_size = checkpoint.get('img_size', img_size)
            spec_num_classes = checkpoint.get('num_classes', num_classes)
            
            state.model = DynamicCNN(
                arch_spec=arch_spec,
                img_size=spec_img_size,
                num_classes=spec_num_classes
            )
            
            state.model.load_state_dict(checkpoint['model_state_dict'])
        
        else:
            # Fallback for old SimpleCNN models
            state.model = model_loader.load_model(model_path, img_size=img_size, num_classes=num_classes)
        
        state.model.to(state.device)
        state.model.eval() # Set model to evaluation mode
        
        # print("Running initial forward pass to populate activation keys...")
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, img_size, img_size).to(state.device)
            state.model(dummy_input)
        state.model_layers = model_loader.collect_layer_metadata(state.model)

        shape_names = sorted(state.class_map.values())
        app.shape_selector["values"] = ["All"] + shape_names
        app.shape_filter_var.set("All")
        
        update_image_filter(app)

        main_controller.populate_layer_selector(app)
        app.status_var.set(f"Model '{os.path.basename(model_path)}' loaded. Ready to explore.")
        enable_controls(app, True)

    except Exception as exc:
        messagebox.showerror("Loading Error", f"An error occurred: {exc}")
        enable_controls(app, False)


def refresh_datasets(app) -> None:
    """Reload datasets from disk and update selectors."""
    current_dataset = app.dataset_selector.get()
    datasets = find_datasets()
    app.dataset_selector["values"] = datasets

    if current_dataset and current_dataset in datasets:
        app.dataset_selector.set(current_dataset)
        on_dataset_selected(app)
        return

    if datasets:
        app.dataset_selector.set(datasets[0])
        on_dataset_selected(app)
        return

    app.dataset_selector.set("")
    app.model_selector.set("")
    app.model_selector["values"] = []
    app.layer_selector.set("")
    app.layer_selector["values"] = []
    enable_controls(app, False)


__all__ = ["on_dataset_selected", "load_model_and_data", "refresh_datasets"]
