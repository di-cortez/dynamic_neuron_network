"""Helpers for instantiating and preparing models for GUI exploration."""
from __future__ import annotations
import os
import json
import torch
from torch import nn
from pipeline.model_builder import DynamicCNN

def load_model(model_path_str: str, state_device: torch.device) -> tuple[nn.Module, dict]:
    """
    Instantiates a DynamicCNN model by loading its architecture from the
    summary.txt file and its weights from the .pth file.
    """

    # 1. Find the summary.txt file based on the model path
    model_dir = os.path.dirname(model_path_str)
    summary_path = os.path.join(model_dir, "summary.txt")

    arch_spec = {}
    img_size = 40  # Default fallback
    num_classes = 6 # Default fallback

    def _load_summary_json(path: str):
        """Attempt to parse the new JSON summary format."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                parsed = json.load(f)
            if isinstance(parsed, list) and parsed:
                return parsed[-1]  # take the latest run
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
        return None

    summary_data = _load_summary_json(summary_path)

    if summary_data:
        arch_spec = {
            'dataset': summary_data.get('dataset', {}),
            'train_params': summary_data.get('train_params', {}),
            'cnn_arch': summary_data.get('cnn_arch', {}),
            'fcnn_arch': summary_data.get('fcnn_arch', {})
        }
        dataset_cfg = arch_spec.get('dataset', {})
        img_size = dataset_cfg.get('image_size', img_size)
        num_classes = dataset_cfg.get('num_classes', num_classes)
        print("Loaded structured arch_spec from summary.txt.")
    else:
        # Legacy fallback: try to parse the old text summary
        try:
            with open(summary_path, 'r', encoding='utf-8') as f:
                content = f.read()

                json_start = content.find("{\n    \"cnn_depth\"")
                if json_start == -1:
                    json_start = content.find("{\n  \"cnn_depth\"") # Try different indent

                json_end = content.find("\n}\n", json_start) + 2

                if json_start != -1 and json_end != -1:
                    arch_json = content[json_start:json_end]
                    flat_arch = json.loads(arch_json)
                    arch_spec = flat_arch
                    print("Loaded arch_spec from legacy summary.txt.")
                else:
                    raise Exception("Could not parse arch_spec JSON from summary.txt")

                for line in content.splitlines():
                    if "- Image size:" in line:
                        img_size = int(line.split(":")[-1].strip().split('x')[0])
                    if "- Class' number:" in line:
                        num_classes = int(line.split(":")[-1].strip())

        except Exception as e:
            print(f"Warning: Could not load arch_spec from summary.txt: {e}")
            print("Falling back to default architecture. This may cause errors.")
            if not arch_spec:
                arch_spec = {
                    'cnn_depth': 2, 'base_width': 16, 'kernel_size': 3,
                    'normalization': 'batchnorm', 'pooling': 'max', 
                    'fc_layers': 2, 'fc_hidden_sizes': [128, 128], 'dropout': 0.0
                }

    # 2. Instantiate the model with the loaded architecture
    model = DynamicCNN(
        arch_spec=arch_spec,
        img_size=img_size,
        num_classes=num_classes
    )
    
    # 3. Load the weights
    checkpoint = torch.load(model_path_str, map_location=state_device)
    
    state_dict = checkpoint
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        
    model.load_state_dict(state_dict)
    model.eval()
    
    # Return both model and the arch_spec (which fc_input_renderer might need)
    return model, arch_spec


def collect_layer_metadata(model: nn.Module) -> dict:
    """
    Return grouped layer names from the model's 'activations' dict.
    This function RENAMES 'flatten' to 'FC Input' for the GUI.
    """
    if not hasattr(model, 'activations') or not model.activations:
        print("Warning: model.activations is empty. No layers to show.")
        return {"CNN": [], "FC": []}
    
    all_keys = list(model.activations.keys())
    
    # --- THIS IS THE KEY ---
    # 1. Rename 'flatten' to 'FC Input' for the GUI
    if 'flatten' in all_keys:
        all_keys[all_keys.index('flatten')] = 'FC Input'
        
    # 2. Hide the internal feature map we use for drawing
    if 'pre_flatten_features' in all_keys:
        all_keys.remove('pre_flatten_features')
    # ---

    # 3. Correctly filter the layers
    cnn_keys = [
        k for k in all_keys 
        if 'fc' not in k and 'FC Input' not in k and 'dropout' not in k
    ]
    fc_keys = [
        k for k in all_keys 
        if 'fc' in k or 'FC Input' in k or 'dropout' in k
    ]
    
    # Helper to get the size for the dropdown label
    def get_size_str(key):
        activation = model.activations.get(key)
        if activation is None:
            # Fallback for keys like 'FC Input' which was 'flatten'
            activation = model.activations.get('flatten')
            
        if activation is not None:
            # For FC layers, show number of neurons (last dim)
            if 'fc' in key or 'FC Input' in key:
                return f"({activation.shape[-1]})"
            # For CNN layers, show ChannelsxHxW
            shape = activation.shape
            if len(shape) == 4: # (B, C, H, W)
                return f"({shape[1]}x{shape[2]}x{shape[3]})"
            return f"({list(shape)})"
        return ""

    cnn_keys_with_size = [f"{k} {get_size_str(k)}" for k in cnn_keys]
    fc_keys_with_size = [f"{k} {get_size_str(k)}" for k in fc_keys]
    
    return {"CNN": cnn_keys_with_size, "FC": fc_keys_with_size}
