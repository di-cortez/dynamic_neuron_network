"""Panel displaying a single activation map with detail overlays."""
from __future__ import annotations

# Tkinter base widgets and variables.
import tkinter as tk
# ttk provides themed Tk widgets (Frame, Button, Combobox, etc.).
from tkinter import ttk


class DetailPanel(ttk.LabelFrame):
    def __init__(self, parent, *, show_grid_var: tk.BooleanVar, stats_var: tk.StringVar) -> None:
        super().__init__(parent, text="Activation Detail", padding=5)

        self.canvas = tk.Canvas(self, bg="gray10", highlightthickness=0, bd=0, relief="flat")
        self.canvas.pack(fill="x", expand=True, pady=(0, 5))

        controls = ttk.Frame(self)
        controls.pack(fill="x", anchor="w")
        self.grid_checkbutton = ttk.Checkbutton(controls, text="Grid", variable=show_grid_var)
        self.grid_checkbutton.pack(side="left")

        stats_frame = ttk.Frame(self)
        stats_frame.pack(fill="x", expand=True)

        stats_label = ttk.Label(stats_frame, textvariable=stats_var, anchor="w")
        stats_label.pack(fill="x", expand=True, padx=5, pady=(2,0))

        # This function will be called whenever the label is resized,
        # setting the wraplength to the label's current width.
        def configure_label_wrap(event):
            # Set wraplength to be slightly less than the frame's width
            # to avoid oscillation or unnecessary wrapping
            width = event.width - 10
            if width > 1:
                stats_label.config(wraplength=width)

        # Bind the configure event to the *parent frame*
        stats_frame.bind("<Configure>", configure_label_wrap)


__all__ = ["DetailPanel"]
