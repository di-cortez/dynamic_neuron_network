from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gui.views.main_window import Application

def clear_panels(app: Application) -> None:
    """Clears all visual elements related to the FC view."""
    app.fc_panel.update_view([])

def update_fc_view(app: Application) -> None:
    """Gathers data and updates the FC visualization panel."""
    state = app.state
    
    # 1. Get the FILTERED list of FC layer names (e.g., ["FC Input (1234)", "fc1 (128)", "relu_fc1 (128)"...])
    # This list is created by model_loader.collect_layer_metadata
    fc_layer_names = state.model_layers.get("FC", []) 
    
    activations = state.model.activations
    
    if not fc_layer_names or not activations:
        clear_panels(app)
        return
        
    layers_data = []
    
    if not hasattr(state.model, 'layer_registry'):
         print("Warning: This appears to be an old model. FC view may not be supported.")
         clear_panels(app)
         return

    # 2. Iterate over the FILTERED list
    for layer_name_str in fc_layer_names:
        layer_name = layer_name_str.split(" ")[0] # Get "FC Input" from "FC Input (1234)"
        
        # Get the activation (use "flatten" as the key for "FC Input")
        activation_key = "flatten" if layer_name == "FC Input" else layer_name
        activation = activations.get(activation_key)
        
        # Get the module (if it exists)
        layer_module = state.model.layer_registry.get(layer_name)
        
        # --- THIS IS THE FIX ---
        # Only add the layer to our draw list if it's the input
        # OR if it's a layer with weights (i.e., nn.Linear)
        
        has_weights = (layer_module and hasattr(layer_module, 'weight'))
        is_input = (layer_name == "FC Input")

        if is_input or has_weights:
            weights = layer_module.weight.data if has_weights else None
            bias = layer_module.bias.data if has_weights and hasattr(layer_module, 'bias') and layer_module.bias is not None else None
                
            layers_data.append({
                "name": layer_name, # This will be "FC Input", "fc1", "fc2", "fc_output"
                "activation": activation.view(-1) if activation is not None else None,
                "weight": weights,
                "bias": bias,
            })
    
    # 3. Pass this CLEAN and FILTERED list (no relu/dropout) to the panel
    app.fc_panel.update_view(layers_data)

