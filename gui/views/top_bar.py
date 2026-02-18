"""Top bar containing dataset and layer selection widgets."""
from __future__ import annotations

# Tkinter base widgets and variables.
import tkinter as tk
# ttk provides themed Tk widgets (Frame, Button, Combobox, etc.).
from tkinter import ttk
from typing import Sequence


class TopBar(ttk.Frame):
    def __init__(
        self,
        parent,
        *,
        dataset_options: Sequence[str],
        layer_type_var: tk.StringVar,
    ) -> None:
        super().__init__(parent, padding=(0, 0, 0, 10))

        # Lay out controls in one horizontal row: dataset selector, model selector, CNN/FC toggle + layer selector.
        row = ttk.Frame(self)
        row.pack(fill="x")
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)
        row.columnconfigure(2, weight=1)

        dataset_col = ttk.Frame(row)
        dataset_col.grid(row=0, column=0, sticky="we", padx=(0, 8))
        ttk.Label(dataset_col, text="Select Dataset:").pack(anchor="w")
        ds_row = ttk.Frame(dataset_col)
        ds_row.pack(fill="x")
        self.dataset_selector = ttk.Combobox(ds_row, values=list(dataset_options), width=34, state="readonly")
        self.dataset_selector.pack(side="left", fill="x", expand=True)
        self.refresh_button = ttk.Button(ds_row, text="Refresh")
        self.refresh_button.pack(side="left", padx=(4, 0))

        model_col = ttk.Frame(row)
        model_col.grid(row=0, column=1, sticky="we", padx=8)
        ttk.Label(model_col, text="Select Model:").pack(anchor="w")
        self.model_selector = ttk.Combobox(model_col, width=40, state="readonly")
        self.model_selector.pack(fill="x")

        right_col = ttk.Frame(row)
        right_col.grid(row=0, column=2, sticky="we", padx=(8, 0))
        right_col.columnconfigure(0, minsize=80)  # give radios a bit more breathing room
        right_col.columnconfigure(1, weight=1)

        radio_col = ttk.Frame(right_col)
        radio_col.grid(row=0, column=0, rowspan=2, sticky="w")
        self.cnn_radio = ttk.Radiobutton(radio_col, text="CNN", variable=layer_type_var, value="CNN")
        self.cnn_radio.pack(anchor="w")
        self.fc_radio = ttk.Radiobutton(radio_col, text="FC", variable=layer_type_var, value="FC")
        self.fc_radio.pack(anchor="w", pady=(2, 0))

        ttk.Label(right_col, text="Select Layer:").grid(row=0, column=1, sticky="w", pady=(0, 2))
        self.layer_selector = ttk.Combobox(right_col, width=30, state="readonly")
        self.layer_selector.grid(row=1, column=1, sticky="we")


__all__ = ["TopBar"]
