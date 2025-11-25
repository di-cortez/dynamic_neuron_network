
"""Orchestrator for FC network visualisation."""
from __future__ import annotations

from typing import Dict, List, TYPE_CHECKING

from .connection_renderer import ConnectionRenderer
from .constants import MAX_NEURONS_TO_DRAW
from .data_prep import prepare_single_layer_data
from .layer_renderer import LayerRenderer
from .layout_utils import pick_x_positions

if TYPE_CHECKING:
    from gui.state import UIState

class NetworkDrawer:
    """Coordinates drawing of neurons and connections."""

    def __init__(self, panel, icon_factory=None):
        self.panel = panel
        self.canvas = panel.canvas
        self.icon_factory = icon_factory 
        self.layer_renderer = LayerRenderer(self.canvas, panel.neuron_tags, self.icon_factory)
    
    def draw_network(self, layers_data: List[Dict], threshold: float, state: UIState | None = None):
        self.canvas.delete("network_item")
        self.panel.neuron_tags.clear()
        self.panel.update_idletasks()

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()

        if not layers_data or all(d.get("activation") is None for d in layers_data):
            self.canvas.create_text(
                canvas_w / 2, canvas_h / 2,
                text="FC activation data not available.",
                anchor="center", font=("", 10), tags="network_item"
            )
            return

        num_layers = len(layers_data)
        x_positions = pick_x_positions(canvas_w, num_layers)
        selected_neurons = self.panel.selected_neurons
        
        model = state.model if state else None
        fc_input_map = None
        fc_input_map_shape = None
        
        if model and hasattr(model, 'activations') and hasattr(model, 'fc_input_map_shape'):
            fc_input_map = model.activations.get('pre_flatten_features')
            fc_input_map_shape = model.fc_input_map_shape

        # --- Process and store all layer data first ---
        processed_layers = []
        for i, layer_info in enumerate(layers_data):
            vector = layer_info["activation"] 
            if vector is None:
                processed_layers.append({
                    "name": layer_info["name"], "vector": [], "subsampled": False,
                    "indices": [], "x_pos": x_positions[i], "coords": []
                })
                continue

            # --- THIS IS THE FIX ---
            # We must unpack 3 values, not 2, as expected by your data_prep.py
            subsampled_vector, subsampled, indices = prepare_single_layer_data(
                vector, MAX_NEURONS_TO_DRAW
            )
            # --- END OF FIX ---
            
            processed_layers.append({
                "name": layer_info["name"],
                "vector": subsampled_vector, # Use the returned subsampled vector
                "subsampled": subsampled,
                "indices": indices,
                "x_pos": x_positions[i],
                "coords": [] # To be filled next
            })

        # --- First Pass: Draw all layers and store their node coordinates ---
        for i in range(num_layers):
            layer = processed_layers[i]
            is_output = (i == num_layers - 1)
            
            if layer["name"] == 'FC Input' and fc_input_map is not None and fc_input_map_shape is not None:
                coords = self.layer_renderer.draw_fc_input_visual(
                    fc_input_map=fc_input_map,
                    map_shape=fc_input_map_shape,
                    x_center=layer["x_pos"],
                    title=layer["name"],
                    is_subsampled=layer["subsampled"],
                    subsampled_indices=layer["indices"], 
                    selected_neurons=selected_neurons
                )
            else:
                coords = self.layer_renderer.draw_layer(
                    layer["vector"], layer["x_pos"], layer["name"],
                    layer["subsampled"], layer["indices"], selected_neurons,
                    is_output_layer=is_output
                )
            
            layer["coords"] = coords

        # --- Second Pass: Draw all connections between layers ---
        connection_renderer = ConnectionRenderer(self.canvas, threshold)
        for i in range(num_layers - 1):
            layer1 = processed_layers[i]
            layer2 = processed_layers[i+1]
            
            weight_tensor = layers_data[i+1]["weight"]
            
            if weight_tensor is None:
                continue 

            connection_renderer.draw_pair(
                layer1["coords"], layer2["coords"],
                weight_tensor,
                layer1["indices"], layer2["indices"], 
                layer1["name"], layer2["name"],
                selected_neurons,
                layer1["vector"] 
            )

        # --- Third Pass: Redraw layers so nodes are on top of connections ---
        for i in range(num_layers):
            layer = processed_layers[i]
            is_output = (i == num_layers - 1)
            
            # Redraw text for FC Input layer
            if layer["name"] == 'FC Input' and fc_input_map is not None and fc_input_map_shape is not None:
                 self.layer_renderer.draw_layer_text(
                    layer["x_pos"], layer["name"], 
                    len(layer["indices"]), # Use length of subsampled indices
                    layer["subsampled"]
                )
            else:
                # Redraw full layer for all other layers
                self.layer_renderer.draw_layer(
                    layer["vector"], layer["x_pos"], layer["name"],
                    layer["subsampled"], layer["indices"], selected_neurons,
                    is_output_layer=is_output
                )

        self.canvas.create_text(
            canvas_w / 2, 10,
            text="Right-click a neuron to highlight connections | Double-click to reset view",
            font=("", 8), fill="gray50", anchor="n", tags="network_item"
        )

