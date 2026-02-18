"""
Specialized renderer for the 'flatten' layer (FC Input).

Draws the un-flattened feature maps as a series of 2D grids,
and calculates coordinates for the subsampled neurons.
"""
from __future__ import annotations
# Tkinter base widgets and variables.
import tkinter as tk
from typing import Dict, List, Sequence, Tuple, Optional
import numpy as np
import torch
from .layout_utils import compute_y_positions

# --- Constants for drawing ---
MAP_PADDING_Y = 10      # Vertical padding between feature maps
PIXEL_SIZE = 4          # Size of each 'pixel' in the grid
PIXEL_GAP = 1           # Gap between pixels
MAP_LABEL_FONT = ("", 8, "italic")
NODE_LABEL_FONT = ("", 7, "bold")
SELECTED_RING_COLOR = "#0d47a1"
SELECTED_RING_WIDTH = 2

# Cache for PhotoImage objects to prevent garbage collection
_image_cache = {}

def draw_fc_input_layer(
    canvas: tk.Canvas,
    neuron_tags: Dict[int, Tuple[str, int]],
    vector: Sequence[float],
    indices: Sequence[int],
    full_feature_map: torch.Tensor,
    map_shape: Tuple[int, int, int],
    x_center: float,
    title: str,
    selected_neurons: Dict[str, int],
    redraw: bool = False
) -> List[Tuple[float, float]]:
    """
    Draws the FC Input layer as a stack of 2D feature maps.
    
    Args:
        canvas: The tk.Canvas to draw on.
        neuron_tags: Dict to store tag_id -> (layer_name, index) mapping.
        vector: The 1D array of subsampled activation values.
        indices: The 1D array of original (flattened) indices for the subsampled values.
        full_feature_map: The complete (C, H, W) activation tensor.
        map_shape: The (C, H, W) shape tuple.
        x_center: The x-coordinate for the center of this layer column.
        title: The name of the layer (e.g., "FC Input").
        selected_neurons: Dict of selected neuron indices.
        redraw: If True, skips creating text/images and just draws selection highlights.

    Returns:
        A list of (x, y) coordinates, one for each subsampled neuron.
    """
    global _image_cache
    if not redraw:
        _image_cache.clear() # Clear cache on a full draw

    canvas_h = canvas.winfo_height()
    
    C, H, W = map_shape
    H_pixels = H * PIXEL_SIZE + (H - 1) * PIXEL_GAP
    W_pixels = W * PIXEL_SIZE + (W - 1) * PIXEL_GAP
    
    # Calculate total height of all maps
    total_maps_height = (C * H_pixels) + ((C - 1) * MAP_PADDING_Y)
    
    # Calculate top-most Y position
    y_start = (canvas_h - total_maps_height) / 2
    if y_start < 20: # Ensure some top padding
        y_start = 20 

    # --- Create a lookup for subsampled neurons ---
    # Map flat_index -> (activation, subsampled_index)
    subsampled_lookup = {indices[i]: (vector[i], i) for i in range(len(indices))}
    selected_subsampled_index = selected_neurons.get(title)

    coords = [None] * len(vector) # Pre-allocate coordinate list

    # --- Normalize the *entire* feature map for consistent coloring ---
    f_min = full_feature_map.min().item()
    f_max = full_feature_map.max().item()
    f_range = f_max - f_min
    if f_range < 1e-6:
        f_range = 1e-6

    # --- Draw each Channel's Map ---
    current_y = y_start
    for c in range(C):
        map_x_start = x_center - (W_pixels / 2)
        map_y_start = current_y
        
        # --- Use PhotoImage for performance ---
        image_key = f"map_{c}"
        if not redraw:
            # Create a (H, W) numpy array of color values
            channel_data = full_feature_map[c]
            
            # Normalize to 0-255
            norm_data = ((channel_data - f_min) / f_range * 255.0).numpy().astype(np.uint8)
            
            # Create an RGB image (all channels the same for grayscale)
            rgb_data = np.stack([norm_data] * 3, axis=-1)
            
            # Use PIL to create and resize the image
            from PIL import Image, ImageTk
            pil_img = Image.fromarray(rgb_data, 'RGB')
            # Resize using NEAREST to keep sharp pixels
            pil_img_resized = pil_img.resize((int(W_pixels), int(H_pixels)), Image.NEAREST)
            
            photo = ImageTk.PhotoImage(pil_img_resized)
            _image_cache[image_key] = photo # Store in cache
            
            # Draw the image on the canvas
            canvas.create_image(x_center, map_y_start + H_pixels / 2, image=photo, tags="network_item")
            
            # Draw Channel Label
            canvas.create_text(
                x_center, map_y_start - 5,
                text=f"Channel {c}",
                font=MAP_LABEL_FONT,
                anchor="s",
                fill="gray50",
                tags="network_item"
            )

        # --- Draw highlights for subsampled pixels in this channel ---
        for h in range(H):
            for w in range(W):
                # Convert (c, h, w) to flattened index
                flat_index = (c * H * W) + (h * W) + w
                
                if flat_index in subsampled_lookup:
                    activation_val, subsampled_idx = subsampled_lookup[flat_index]
                    
                    # Calculate pixel's center coordinate
                    pixel_x = map_x_start + (w * (PIXEL_SIZE + PIXEL_GAP)) + (PIXEL_SIZE / 2)
                    pixel_y = map_y_start + (h * (PIXEL_SIZE + PIXEL_GAP)) + (PIXEL_SIZE / 2)
                    
                    # Store this coordinate
                    coords[subsampled_idx] = (pixel_x, pixel_y)
                    
                    # Check if this node is selected
                    is_selected = (selected_subsampled_index == subsampled_idx)
                    
                    if is_selected:
                        # Draw a selection ring
                        ring_id = canvas.create_oval(
                            pixel_x - PIXEL_SIZE, pixel_y - PIXEL_SIZE,
                            pixel_x + PIXEL_SIZE, pixel_y + PIXEL_SIZE,
                            outline=SELECTED_RING_COLOR,
                            width=SELECTED_RING_WIDTH,
                            tags="network_item"
                        )
                        neuron_tags[ring_id] = (title, subsampled_idx)
                    
                    # Draw subsampled index label
                    if not redraw:
                        label_id = canvas.create_text(
                            pixel_x, pixel_y,
                            text=str(subsampled_idx),
                            font=NODE_LABEL_FONT,
                            fill="white" if activation_val < 0.2 else "black",
                            state="disabled",
                            tags="network_item"
                        )

        current_y += H_pixels + MAP_PADDING_Y

    # --- Draw layer title at the bottom ---
    if not redraw:
        canvas.create_text(
            x_center,
            canvas_h - 15,
            text=f"{title} ({C}x{H}x{W})",
            font=("", 9, "bold"),
            anchor="s",
            tags="network_item",
        )
        canvas.create_text(
            x_center,
            canvas_h - 30,
            text=f"(showing {len(vector)} subsampled nodes)",
            font=("", 7, "italic"),
            anchor="s",
            fill="gray",
            tags="network_item",
        )

    # Filter out any None coords (if subsampling was weird)
    final_coords = [c for c in coords if c is not None]
    return final_coords
