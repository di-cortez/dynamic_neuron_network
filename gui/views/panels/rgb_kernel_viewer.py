from __future__ import annotations
# Tkinter base widgets and variables.
import tkinter as tk
# ttk provides themed Tk widgets (Frame, Button, Combobox, etc.).
from tkinter import ttk
from typing import Callable

# Make sure this import path is correct for your project structure
from core.utils.formatting import format_weight

def create_rgb_kernel_viewer(
    parent, 
    title: str, 
    weights,  # Expected shape [3, k, k]
    on_channel_change: Callable[[int], None]
):
    """
    Create a viewer for a 3-channel (RGB) kernel, displaying all three
    channels stacked vertically to save horizontal space.
    """
    kernel_size = weights.shape[1]

    frame = ttk.Frame(parent)
    frame.pack(fill="x", expand=True)

    # --- Header ---
    header = ttk.Frame(frame)
    header.pack(pady=(0, 5), fill="x")
    ttk.Label(header, text=title, font=("", 10, "bold")).pack(side="left")
    
    channels_container = ttk.Frame(frame)
    channels_container.pack(fill="x", expand=True, padx=5, pady=5)

    # total_sum = float(weights.sum().item())
    # ttk.Label(header, text=f"(Total Sum: {total_sum:.4f})", font=("", 9)).pack(side="left", padx=(8, 0))

    channel_names = ["Red Channel (0)", "Green Channel (1)", "Blue Channel (2)"]
    channel_colors = ["#FFEEEE", "#EEFFEE", "#EEEEFF"] 

    style = ttk.Style()

    # --- Main container for the 3 channels (now packs vertically) ---
    channels_container = ttk.Frame(frame)
    channels_container.pack(fill="x", expand=True, padx=5, pady=5)

    channel_names = ["Red Channel (0)", "Green Channel (1)", "Blue Channel (2)"]
    channel_colors = ["#FFEEEE", "#EEFFEE", "#EEEEFF"] 

    style = ttk.Style()

    for i in range(3):
        # --- MODIFICATION ---
        # Calculate the sum for *this* specific channel
        channel_sum = float(weights[i].sum().item())
        
        # Add the sum to the LabelFrame's text
        frame_title = f"{channel_names[i]} (Sum: {channel_sum:.4f})"
        channel_frame = ttk.LabelFrame(channels_container, text=frame_title)
        # --- END MODIFICATION ---
        
        channel_frame.pack(fill="x", expand=True, padx=5, pady=2, ipady=5)
        
        click_callback = lambda e, idx=i: on_channel_change(idx)
        channel_frame.bind("<Button-1>", click_callback)

        # --- Matrix Frame (inside the LabelFrame) ---
        matrix_frame = ttk.Frame(channel_frame)
        matrix_frame.pack(padx=5, pady=(0, 5))
        
        style_name = f'Channel{i}.TLabel'
        style.configure(style_name, anchor="center", background=channel_colors[i], padding=(2, 2))

        for r in range(kernel_size):
            for c in range(kernel_size):
                weight_val = weights[i, r, c].item()
                label = ttk.Label(matrix_frame, text=format_weight(weight_val), width=8, style=style_name)
                label.grid(row=r, column=c, padx=1, pady=1, sticky='nsew')
                label.bind("<Button-1>", click_callback)
    
    parent.after(1, lambda: on_channel_change(0))

    return frame