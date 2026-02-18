"""Panel reserving space for convolution kernel viewers."""
from __future__ import annotations
# Tkinter base widgets and variables.
import tkinter as tk
# ttk provides themed Tk widgets (Frame, Button, Combobox, etc.).
from tkinter import ttk
from typing import TYPE_CHECKING

from gui.widgets.channel_viewer import create_channel_viewer
from gui.views.panels.rgb_kernel_viewer import create_rgb_kernel_viewer

if TYPE_CHECKING:
    from gui.state import UIState


class KernelPanel(ttk.LabelFrame):
    def __init__(self, parent) -> None:
        super().__init__(parent, text="Kernel Panel", padding=5)

        # --- Create a scrollable area ---
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # 1. Canvas holds all the content
        self._canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        
        # 2. Scrollbar controls the canvas
        self._scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        
        # 3. This frame is *inside* the canvas and will hold our widgets
        self._content_frame = ttk.Frame(self._canvas)

        # Link scrollbar and canvas
        self._canvas.configure(yscrollcommand=self._scrollbar.set)
        
        # Grid layout
        self._canvas.grid(row=0, column=0, sticky="nsew")
        self._scrollbar.grid(row=0, column=1, sticky="ns")

        # This creates a "window" inside the canvas that holds the content frame
        self._canvas_window = self._canvas.create_window((0, 0), window=self._content_frame, anchor="nw")

        # --- End scrollable area setup ---

        # The placeholder is a widget *inside* the content frame
        self._placeholder = ttk.Label(self._content_frame, text="Select a CNN filter to see its kernel.")
        self._active_view = None # This will be the (e.g., RGB) viewer frame
        
        # Bind resize events to update the scroll region
        self._content_frame.bind("<Configure>", self._on_frame_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        
        self.show_placeholder() # Show placeholder on startup

    def _on_frame_configure(self, event=None):
        """Updates the canvas scrollregion when the content frame's size changes."""
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event=None):
        """Updates the width of the content frame to match the canvas (for fill="x")."""
        self._canvas.itemconfig(self._canvas_window, width=self._canvas.winfo_width())

    def _clear_content(self):
        """Destroys all children of the content_frame."""
        if self._active_view and self._active_view.winfo_exists():
            self._active_view.destroy()
        self._active_view = None
        
        if self._placeholder and self._placeholder.winfo_exists():
            self._placeholder.pack_forget()

    def show_placeholder(self):
        """ Hides any active kernel view and shows the placeholder text. """
        current_scroll_pos = self._canvas.yview()
        
        self._clear_content()
        # Re-create the placeholder if it was destroyed (shouldn't be, but safe)
        if not self._placeholder or not self._placeholder.winfo_exists():
             self._placeholder = ttk.Label(self._content_frame, text="Select a CNN filter to see its kernel.")
        
        self._placeholder.pack(pady=20, fill="both", expand=True)

        self._content_frame.update_idletasks()
        self._canvas.yview_moveto(current_scroll_pos[0])

    def show_kernel_weights(self, state: UIState, layer_name: str, filter_index: int):
        """ 
        Hides the placeholder and builds/shows the correct
        kernel viewer for the selected filter.
        """
        current_scroll_pos = self._canvas.yview()
        self._clear_content()
        
        # Create a new frame to hold the new view *inside the content frame*
        self._active_view = ttk.Frame(self._content_frame)
        self._active_view.pack(fill="both", expand=True)

        # --- This logic is moved from cnn_controller ---
        
        if not hasattr(state.model, 'layer_registry'):
            layer = getattr(state.model, layer_name, None)
        else:
            layer = state.model.layer_registry.get(layer_name)

        if not layer or not hasattr(layer, 'weight'):
            print(f"Error: Could not find weights for '{layer_name}'.")
            self.show_placeholder()
            return
            
        if create_channel_viewer is None:
            print("Error: ChannelViewer not loaded. Cannot display weights.")
            self.show_placeholder()
            return

        weights = layer.weight.data[filter_index].detach().cpu()
        bias = layer.bias.data[filter_index].detach().cpu() if hasattr(layer, 'bias') and layer.bias is not None else None
        in_channels = weights.shape[0]

        bias_text = f"Bias: {bias.item():>7.4f}" if bias is not None else "Bias: N/A (BatchNorm)"
        ttk.Label(self._active_view, text=f"Input Channels: {in_channels}", font=("", 10)).pack(pady=(5, 0))
        ttk.Label(self._active_view, text=bias_text, font=("", 10, "bold")).pack(pady=(0, 5))

        def on_channel_change(index: int) -> None:
            state.selected_kernel_channel = index

        # Auto-switch between RGB and standard viewer
        if in_channels == 3 and create_rgb_kernel_viewer:
            create_rgb_kernel_viewer(
                parent=self._active_view,
                title=f"Filter {filter_index} Weights (RGB)",
                weights=weights,
                on_channel_change=on_channel_change
            )
        else:
            init_channel = getattr(state, 'selected_kernel_channel', 0)
            if not (0 <= init_channel < in_channels):
                init_channel = 0
            state.selected_kernel_channel = init_channel
            
            create_channel_viewer(
                self._active_view, 
                "Channel Viewer", 
                weights, 
                in_channels, 
                on_channel_change, 
                initial_index=init_channel
            )
        

        self._content_frame.update_idletasks()
        self._canvas.yview_moveto(current_scroll_pos[0])
        # self._canvas.yview_moveto(0) # Scroll to top

