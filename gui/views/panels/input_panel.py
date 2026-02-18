"""Input panel containing image preview and metadata labels."""
from __future__ import annotations

# Tkinter base widgets and variables.
import tkinter as tk
# ttk provides themed Tk widgets (Frame, Button, Combobox, etc.).
from tkinter import ttk


class InputPanel(ttk.LabelFrame):
    def __init__(
        self,
        parent,
        *,
        index_var: tk.StringVar,
        shape_filter_var: tk.StringVar,
        show_grid_var: tk.BooleanVar,
        label_var: tk.StringVar,
        pred_var: tk.StringVar,
        shape_color_var: tk.StringVar,
        bg_color_var: tk.StringVar,
    ) -> None:
        super().__init__(parent, text="Input Image", padding=10)

        # --- Top control frame for navigation and filtering ---
        self.control_frame = ttk.Frame(self)
        self.control_frame.pack(pady=(0, 10), fill="x")

        self.prev_button = ttk.Button(self.control_frame, text="<")
        self.prev_button.pack(side="left")

        self.index_entry = ttk.Entry(self.control_frame, textvariable=index_var, width=8)
        self.index_entry.pack(side="left", padx=5)

        self.next_button = ttk.Button(self.control_frame, text=">")
        self.next_button.pack(side="left", padx=(0, 15))

        self.shape_selector = ttk.Combobox(
            self.control_frame,
            textvariable=shape_filter_var,
            state="readonly",
            width=15,
        )
        self.shape_selector.pack(side="left")

        # --- Main canvas for the combined RGB image ---
        self.image_canvas = tk.Canvas(self, bg="black")
        self.image_canvas.pack(pady=5, fill="both", expand=True)

        # --- Frame for the RGB channel canvases ---
        channel_outer_frame = ttk.Frame(self)
        channel_outer_frame.pack(pady=(10, 0))

        # Use a sub-frame to center the channel displays
        channel_inner_frame = ttk.Frame(channel_outer_frame)
        channel_inner_frame.pack()

        # Create each channel display (canvas + label)
        self.blue_channel_canvas, self.green_channel_canvas, self.red_channel_canvas = self._create_channel_views(channel_inner_frame)

        # --- Bottom frame for options and metadata ---
        bottom_frame = ttk.Frame(self)
        bottom_frame.pack(anchor="w", pady=(10, 0), fill="x")
        
        options_frame = ttk.Frame(bottom_frame)
        options_frame.pack(anchor="w")
        self.grid_checkbutton = ttk.Checkbutton(options_frame, text="Grid", variable=show_grid_var)
        self.grid_checkbutton.pack(side="left")

        ttk.Label(bottom_frame, textvariable=label_var).pack(anchor="w", pady=(5, 0))
        ttk.Label(bottom_frame, textvariable=pred_var).pack(anchor="w")

        color_frame = ttk.Frame(bottom_frame)
        color_frame.pack(anchor="w", pady=(5, 0))
        ttk.Label(color_frame, textvariable=shape_color_var).pack(side="left")
        ttk.Label(color_frame, textvariable=bg_color_var).pack(side="left", padx=(12, 0))

    def _create_channel_views(self, parent) -> list[tk.Canvas]:
        """Creates the three canvases and labels for RGB channels."""
        canvases = []
        channel_info = [
            ("Blue channel", "#0000AA"),
            ("Green channel", "#00AA00"),
            ("Red channel", "#AA0000")
        ]
        
        for i, (text, color) in enumerate(channel_info):
            frame = ttk.Frame(parent)
            frame.pack(side="left", padx=10, fill="x", expand=True)
            
            label = ttk.Label(frame, text=text, anchor="center")
            label.pack()
            
            canvas = tk.Canvas(frame, width=110, height=110, borderwidth=1, relief="solid", bg="black")
            canvas.pack()
            canvases.append(canvas)
            
        return canvases

__all__ = ["InputPanel"]
