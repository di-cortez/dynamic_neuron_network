"""High-level controllers for main application state and input panel."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageTk
from torchvision import transforms

from gui.services import dataset_service
from gui.widgets.grid_overlay import draw_pixel_grid
from . import cnn_controller, fc_controller


def populate_layer_selector(app) -> None:
    """Populates the layer dropdown based on the selected view (CNN/FC)."""
    layer_type = app.layer_type_var.get()
    app.switch_view(layer_type)
    layers = app.state.model_layers.get(layer_type, []) if app.state.model_layers else []
    app.layer_selector["values"] = layers
    app.state.selected_layer_name = None
    app.state.selected_filter_index = -1
    if layers:
        app.layer_selector.set(layers[0])
        is_fc = layer_type == "FC"
        app.layer_selector.config(state="disabled" if is_fc else "readonly")
    else:
        app.layer_selector.set("")
        app.layer_selector.config(state="readonly")
    update_all_visuals(app)


def update_all_visuals(app) -> None:
    """Updates all visual components of the application."""
    state = app.state
    if not (state.model and state.images_zip and state.file_names):
        return
    update_input_panel(app)
    update_activation_panels(app)

def update_input_panel(app) -> None:
    """Updates the input image panel with the current sample from the filtered list."""
    state = app.state

    state.tk_channel_images.clear()

    try:
        filtered_idx = int(app.index_var.get())
        
        if not state.filtered_indices or not (0 <= filtered_idx < len(state.filtered_indices)):
            app.image_canvas.delete("all")
            app.blue_channel_canvas.delete("all")
            app.green_channel_canvas.delete("all")
            app.red_channel_canvas.delete("all")
            app.status_var.set("No images found for this filter.")
            return

        actual_file_idx = state.filtered_indices[filtered_idx]
        filename = state.file_names[actual_file_idx]

        image = dataset_service.read_image(state.images_zip, filename)

        # Determine dominant colors to set background and labels.
        arr = np.array(image)
        flat = arr.reshape(-1, 3)
        colors, counts = np.unique(flat, axis=0, return_counts=True)
        order = np.argsort(counts)[::-1]
        bg_rgb = tuple(int(x) for x in colors[order[0]]) if len(order) > 0 else (0, 0, 0)
        shape_rgb = tuple(int(x) for x in colors[order[1]]) if len(order) > 1 else bg_rgb

        # --- Main Image Display ---
        app.image_canvas.update_idletasks()
        canvas_width = app.image_canvas.winfo_width() or 280
        canvas_height = app.image_canvas.winfo_height() or 280
        new_size = min(canvas_width, canvas_height)
        offset_x = max((canvas_width - new_size) // 2, 0)
        offset_y = max((canvas_height - new_size) // 2, 0)
        resized = image.resize((new_size, new_size), Image.NEAREST)

        bg_hex = "#{:02x}{:02x}{:02x}".format(*bg_rgb)
        app.image_canvas.configure(bg=bg_hex)
        tk_image = ImageTk.PhotoImage(resized)
        app.image_canvas.delete("all")
        app.image_canvas.create_image(offset_x, offset_y, image=tk_image, anchor="nw")
        state.tk_main_image = tk_image # Store reference

        if app.show_grid_var.get():
            draw_pixel_grid(app.image_canvas, image.size, (new_size, new_size), (offset_x, offset_y))
            
        # --- Channel Image Display ---
        _update_channel_canvases(app, image)

        if not hasattr(state, 'device'):
            # Fallback just in case, though dataset_controller should set it
            state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # --- Model Prediction and Metadata ---
        input_tensor = transforms.ToTensor()(image).unsqueeze(0).to(state.device)
        with torch.no_grad():
            outputs = state.model(input_tensor)
        _, pred_id = torch.max(outputs, 1)

        label_id = int(state.labels_zip.read(filename.replace(".png", ".txt")).decode())
        app.label_var.set(f"True Label: {label_id} ({state.class_map.get(label_id, '?')})")
        app.pred_var.set(f"Prediction: {pred_id.item()} ({state.class_map.get(pred_id.item(), '?')})")

        app.shape_color_var.set(f"Shape Color: {shape_rgb}")
        app.bg_color_var.set(f"Background Color: {bg_rgb}")

        total_filtered = len(state.filtered_indices)
        app.status_var.set(f"Showing image {filtered_idx + 1} / {total_filtered} (File index: {actual_file_idx})")

    except Exception as exc:
        app.status_var.set(f"Error: {exc}")
        app.shape_color_var.set("Shape Color: (---)")
        app.bg_color_var.set("Background Color: (---)")

def _update_channel_canvases(app, pil_image: Image.Image) -> None:
    """Splits an image into RGB channels and displays them on their canvases."""
    state = app.state
    
    if pil_image.mode != "RGB":
        return

    # Split the image into R, G, B channels
    r, g, b = pil_image.split()
    
    # Create a zeroed-out channel to build the color images
    zero_channel = Image.new('L', pil_image.size, 0)

    # Create images for each channel
    red_img = Image.merge("RGB", (r, zero_channel, zero_channel))
    green_img = Image.merge("RGB", (zero_channel, g, zero_channel))
    blue_img = Image.merge("RGB", (zero_channel, zero_channel, b))

    channel_canvases = [
        app.blue_channel_canvas,
        app.green_channel_canvas,
        app.red_channel_canvas
    ]
    channel_images = [blue_img, green_img, red_img]

    for canvas, img in zip(channel_canvases, channel_images):
        canvas.update_idletasks()
        size = min(canvas.winfo_width(), canvas.winfo_height())
        resized_img = img.resize((size, size), Image.NEAREST)
        
        tk_img = ImageTk.PhotoImage(resized_img)
        state.tk_channel_images.append(tk_img) # IMPORTANT: Store reference
        
        canvas.delete("all")
        canvas.create_image(0, 0, image=tk_img, anchor="nw")


def update_activation_panels(app) -> None:
    """Routes the update request to the appropriate controller (CNN or FC)."""
    layer_type = app.layer_type_var.get()

    # Clear panels to prevent leftover visuals from other views
    cnn_controller.clear_panels(app)
    fc_controller.clear_panels(app)

    if not app.state.model:
        return

    if layer_type == "FC":
        fc_controller.update_fc_view(app)
    else: # CNN
        cnn_controller.update_cnn_view(app)
