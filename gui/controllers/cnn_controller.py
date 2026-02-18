"""Controllers for the CNN visualization view."""


from __future__ import annotations

from PIL import Image, ImageTk
# ttk provides themed Tk widgets (Frame, Button, Combobox, etc.).
from tkinter import ttk

from gui.widgets.feature_map_canvas import visualize_feature_maps
from gui.widgets.grid_overlay import draw_detail_pixel_grid

import torch

def clear_panels(app) -> None:
    """Clears all visual elements related to the CNN view."""
    update_activation_detail(app, None, -1, 0.0, 1.0)
    
    # --- UPDATED: Just tell the panel to show its placeholder ---
    app.kernel_panel_frame.show_placeholder()
    
    app.activation_grid_canvas.delete("all")

def update_cnn_view(app) -> None:
    """Updates all panels in the CNN view."""
    state = app.state
    layer_label = app.layer_selector.get()
    if not layer_label:
        return

    layer_name = layer_label.split(" ")[0]
    activation_tensor = state.model.activations.get(layer_name)
    
    if activation_tensor is None:
        print(f"Warning: No activation found for key '{layer_name}'")
        app.activation_grid_canvas.delete("all")
        update_activation_detail(app, None, -1, 0.0, 1.0)
        app.kernel_panel_frame.show_placeholder() # Use new function
        return

    if state.selected_layer_name != layer_name:
        state.selected_layer_name = layer_name
        state.selected_filter_index = -1

    state.tk_grid_images.clear()
    
    feature_maps = activation_tensor.squeeze(0).detach().cpu()

    # --- Global (Layer-wise) Normalization Logic ---
    layer_min, layer_max = feature_maps.min(), feature_maps.max()
    
    if 'relu' not in layer_name and 'pool' not in layer_name and layer_min < -1e-5:
        abs_max = max(abs(layer_min), abs(layer_max))
        norm_min, norm_max = -abs_max, abs_max
    else:
        norm_min, norm_max = layer_min, layer_max
    
    state.last_detail_norm_min = norm_min
    state.last_detail_norm_max = norm_max
    
    visualize_feature_maps(
        app.activation_grid_canvas, 
        feature_maps, 
        state.tk_grid_images,
        norm_min.item(),
        norm_max.item()
    )

    if 0 <= state.selected_filter_index < feature_maps.shape[0]:
        update_activation_detail(
            app,
            feature_maps,
            state.selected_filter_index,
            norm_min.item(),
            norm_max.item()
        )
        # --- UPDATED: Call new KernelPanel function ---
        if "conv" in layer_name:
            app.kernel_panel_frame.show_kernel_weights(
                state,
                layer_name,
                state.selected_filter_index
            )
        else:
            app.kernel_panel_frame.show_placeholder()
    else:
        # Default to the first filter when none is selected, mirroring the initial dataset auto-load.
        if feature_maps.shape[0] > 0:
            state.selected_filter_index = 0
            update_activation_detail(app, feature_maps, 0, norm_min.item(), norm_max.item())
            if "conv" in layer_name:
                app.kernel_panel_frame.show_kernel_weights(state, layer_name, 0)
            else:
                app.kernel_panel_frame.show_placeholder()
        else:
            update_activation_detail(app, None, -1, norm_min.item(), norm_max.item())
            app.kernel_panel_frame.show_placeholder()
            
    # --- The old update_kernel_panel call is GONE ---


def on_grid_click(app, event) -> None:
    canvas = event.widget
    if not hasattr(canvas, "viz_info"): return
    
    x = canvas.canvasx(event.x)
    y = canvas.canvasy(event.y)
    
    info = canvas.viz_info
    
    col = int(x // (info["img_w"] + info["pad"]))
    row = int(y // (info["img_h"] + info["pad"]))
    filter_index = int(row * info["cols"] + col) 

    maps = info.get("maps")
    if maps is None or not (0 <= filter_index < maps.shape[0]): return

    app.state.selected_filter_index = filter_index
    update_cnn_view(app)


def update_activation_detail(app, feature_maps, filter_index: int, norm_min: float, norm_max: float) -> None:
    state = app.state
    state.last_detail_maps = feature_maps
    state.last_detail_index = filter_index
    
    app.detail_canvas.delete("all")
    if feature_maps is None or filter_index < 0:
        app.detail_frame.config(text="Activation Detail")
        app.stats_var.set("Stats: (select a filter)")
        app.detail_canvas.config(height=100)
        return

    app.detail_frame.config(text=f"Activation Detail (Filter {filter_index})")
    selected_map = feature_maps[filter_index]
    
    min_val, max_val = selected_map.min().item(), selected_map.max().item()
    app.stats_var.set(
        f"Channel: [{min_val:.3f}, {max_val:.3f}] | Layer Norm: [{norm_min:.3f}, {norm_max:.3f}]"
    )

    denominator = norm_max - norm_min + 1e-8
    normalized = (selected_map - norm_min) / denominator
    normalized = torch.clamp(normalized, 0.0, 1.0)
    detail_data = (normalized * 255).byte().numpy()

    app.detail_canvas.update_idletasks()
    size = max(16, app.detail_canvas.winfo_width() - 10)
    
    pil_img = Image.fromarray(detail_data).resize((size, size), Image.NEAREST)
    state.tk_detail_image = ImageTk.PhotoImage(pil_img)
    
    app.detail_canvas.config(height=size + 10) 
    app.detail_canvas.create_image(5, 5, image=state.tk_detail_image, anchor="nw")

    if app.show_detail_grid_var.get():
        draw_detail_pixel_grid(app.detail_canvas, selected_map.shape, (size, size), (5, 5))


# --- This function is now GONE, as its logic is inside KernelPanel ---
# def update_kernel_panel(app, layer_name: str | None, filter_index: int) -> None:
#     ...


def on_detail_canvas_resize(app, _event=None) -> None:
    """Callback to redraw the detail canvas on resize."""
    maps = getattr(app.state, 'last_detail_maps', None)
    index = getattr(app.state, 'last_detail_index', -1)
    norm_min = getattr(app.state, 'last_detail_norm_min', 0.0)
    norm_max = getattr(app.state, 'last_detail_norm_max', 1.0)
    
    update_activation_detail(app, maps, index, norm_min, norm_max)
