"""Navigation-related callbacks for dataset browsing."""
from __future__ import annotations

from gui.controllers import main_controller

def update_image_filter(app) -> None:
    """Filters the image list based on the selected shape and updates the view."""
    state = app.state
    selected_shape = app.shape_filter_var.get()

    if selected_shape == "All":
        # If "All" is selected, the filtered list is just all possible indices
        state.filtered_indices = list(range(len(state.file_names)))
    else:
        # Otherwise, get the pre-calculated list of indices for that shape
        state.filtered_indices = state.shape_to_indices.get(selected_shape, [])

    # After filtering, reset the index to 0 and update all visuals
    # This will show the first image of the newly filtered set
    app.index_var.set("0")
    main_controller.update_all_visuals(app)


def show_previous_image(app) -> None:
    """Navigates to the previous image in the filtered list."""
    state = app.state
    if not state.filtered_indices:
        return # Do nothing if the list is empty
        
    try:
        # This is the index within the *filtered* list
        current_filtered_index = int(app.index_var.get())
    except ValueError:
        current_filtered_index = 0
        
    new_filtered_index = max(0, current_filtered_index - 1)
    
    if new_filtered_index != current_filtered_index:
        app.index_var.set(str(new_filtered_index))
        main_controller.update_all_visuals(app)


def show_next_image(app) -> None:
    """Navigates to the next image in the filtered list."""
    state = app.state
    if not state.filtered_indices:
        return # Do nothing if the list is empty

    try:
        current_filtered_index = int(app.index_var.get())
    except ValueError:
        current_filtered_index = 0

    last_filtered_index = len(state.filtered_indices) - 1
    new_filtered_index = min(last_filtered_index, current_filtered_index + 1)

    if new_filtered_index != current_filtered_index:
        app.index_var.set(str(new_filtered_index))
        main_controller.update_all_visuals(app)

def enable_controls(app, is_enabled: bool) -> None:
    """Enables or disables all controls in the input panel."""
    state = "normal" if is_enabled else "disabled"
    # Also disable/enable the shape selector
    if hasattr(app, 'shape_selector'):
        app.shape_selector.config(state="readonly" if is_enabled else "disabled")
        
    for child in app.input_panel.control_frame.winfo_children():
        # The shape selector has its own state logic, so we skip it here
        if child != getattr(app, 'shape_selector', None):
            child.configure(state=state)


def on_canvas_configure(app, _event=None) -> None:
    def _update_scrollregion() -> None:
        bbox = app.activation_panel.canvas.bbox("all")
        app.activation_panel.canvas.configure(scrollregion=bbox)
    app.after_idle(_update_scrollregion)


def on_mousewheel(app, event) -> None:
    direction = 1 if getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0 else -1
    app.activation_panel.canvas.yview_scroll(direction, "units")


__all__ = [
    "update_image_filter",
    "show_previous_image",
    "show_next_image",
    "enable_controls",
    "on_canvas_configure",
    "on_mousewheel",
]
