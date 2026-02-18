# Tkinter base widgets and variables.
import tkinter as tk
# ttk provides themed Tk widgets (Frame, Button, Combobox, etc.).
from tkinter import ttk
from functools import partial
# We need to import the new icon factory
from gui.views.panels.FC_layer.output_icons_asset import OutputIconFactory
from gui.views.panels.FC_layer.network_drawer import NetworkDrawer
from gui.views.panels.FC_layer.canvas_event_handler import CanvasEventHandler

class FCViewPanel(ttk.Frame):
    """A panel for visualizing a fully connected neural network."""

    # --- MODIFICATION: Correctly handle custom 'app_state' argument ---
    def __init__(self, parent, icon_dir_path=None, *args, **kwargs):
        
        # Pop our custom argument *before* calling super()
        # This prevents the 'unknown option "-app_state"' error
        self.state = kwargs.pop('app_state', None)
        
        # Now kwargs is clean and can be passed to the parent
        super().__init__(parent, *args, **kwargs)
        # --- END MODIFICATION ---

        # --- Variable to hold the threshold value ---
        self.edge_threshold_var = tk.DoubleVar(value = 0.7)

        self.selected_neurons = {}  # Maps layer_name -> selected_neuron_index
        self.layer_neuron_counts = {} # Maps layer_name -> total number of neurons
        self.neuron_selector_widgets = {} # Maps layer_name -> dict of selector widgets

        self._create_top_bar()

        # Core components
        self.canvas = tk.Canvas(self, bg="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, side="bottom")
        self.zoom_level = 1.0

        # State management
        self.last_data = None
        self.neuron_tags = {}        # Maps canvas item ID to neuron info

        # --- MODIFICATION: Create and pass the icon_factory ---
        self.icon_factory = OutputIconFactory(icon_dir_path) if icon_dir_path else None
        
        # Delegate drawing and event handling to specialized classes
        self.drawer = NetworkDrawer(self, self.icon_factory) # Pass factory to drawer
        self.event_handler = CanvasEventHandler(self)

    def _create_top_bar(self):
        """Creates the top bar with visualization controls."""
        top_bar = ttk.Frame(self)
        top_bar.pack(fill="x", side="top", padx=5, pady=2)

        threshold_frame = ttk.Frame(top_bar)
        threshold_frame.pack(side="left", padx=(0, 20), fill="y")

        # --- Threshold control remains on the left ---
        ttk.Label(top_bar, text="Edge Threshold:").pack(side="left", padx=(0, 5))
        self.threshold_entry = ttk.Entry(
            top_bar, width=8, textvariable=self.edge_threshold_var
        )
        self.threshold_entry.pack(side="left")
        self.threshold_entry.bind("<Return>", lambda e: self._redraw_canvas())

        scroll_container = ttk.Frame(top_bar)
        scroll_container.pack(fill="x", expand=True, side="left")

        # Create a canvas that will hold the selectors
        self.selectors_canvas = tk.Canvas(scroll_container, highlightthickness=0)
        
        # Create a scrollbar and link it to the canvas
        scrollbar = ttk.Scrollbar(scroll_container, orient="horizontal", command=self.selectors_canvas.xview)
        self.selectors_canvas.configure(xscrollcommand=scrollbar.set)

        # This is the frame that will actually contain the widgets.
        # It will be placed inside the canvas.
        self.selectors_frame = ttk.Frame(self.selectors_canvas)

        # Place the inner frame on the canvas
        self.selectors_canvas.create_window((0, 0), window=self.selectors_frame, anchor="nw")

        # Pack the canvas and scrollbar into the container
        self.selectors_canvas.pack(side="top", fill="x")
        scrollbar.pack(side="bottom", fill="x")

        # Update scroll region when the inner frame size changes
        self.selectors_frame.bind("<Configure>", self._on_frame_configure)


    def _on_frame_configure(self, event=None):
        """Updates the scrollregion and the canvas height to fit content."""
        self.selectors_canvas.configure(scrollregion=self.selectors_canvas.bbox("all"))
        self.selectors_frame.update_idletasks()
        content_height = self.selectors_frame.winfo_reqheight()
        self.selectors_canvas.config(height=content_height)

    def _update_neuron_selectors(self, layers_data: list):
        """Dynamically builds and updates neuron selectors with Prev/Next buttons."""
        for widget in self.selectors_frame.winfo_children():
            widget.destroy()
        self.neuron_selector_widgets.clear()
        self.layer_neuron_counts.clear()

        for layer_info in layers_data:
            layer_name = layer_info["name"]
            activation_tensor = layer_info.get("activation")
            
            # We only create selectors for layers that have an activation
            if activation_tensor is None:
                continue

            # Get number of neurons (last dim)
            num_neurons = activation_tensor.shape[-1]
            self.layer_neuron_counts[layer_name] = num_neurons

            if num_neurons == 0:
                continue

            container = ttk.Frame(self.selectors_frame)
            container.pack(side="left", padx=(0, 20))

            ttk.Label(container, text=f"{layer_name}:").pack(side="left", padx=(0, 5))
            prev_button = ttk.Button(container, text="<", width=3, command=partial(self._change_neuron_selection, layer_name, -1))
            prev_button.pack(side="left")
            label = ttk.Label(container, text="-- / --", width=12, anchor="center")
            label.pack(side="left", padx=3)
            next_button = ttk.Button(container, text=">", width=3, command=partial(self._change_neuron_selection, layer_name, 1))
            next_button.pack(side="left")
            deselect_button = ttk.Button(container, text="Clear", width=5, command=partial(self._deselect_neuron, layer_name))
            deselect_button.pack(side="left", padx=(5, 0))

            self.neuron_selector_widgets[layer_name] = {'label': label, 'prev_button': prev_button, 'next_button': next_button, 'deselect_button': deselect_button}
            self._update_selector_display(layer_name)

    def _update_selector_display(self, layer_name: str):
        """
        Updates the text label and button states for a given layer's selector.
        """
        if layer_name not in self.neuron_selector_widgets:
            return

        widgets = self.neuron_selector_widgets[layer_name]
        num_neurons = self.layer_neuron_counts.get(layer_name, 0)
        selected_index = self.selected_neurons.get(layer_name)

        if selected_index is not None:
            # Display neuron number as 1-based index for user-friendliness
            widgets['label'].config(text=f"{selected_index + 1} / {num_neurons}")
            widgets['prev_button'].config(state="normal" if selected_index > 0 else "disabled")
            widgets['next_button'].config(state="normal" if selected_index < num_neurons - 1 else "disabled")
            widgets['deselect_button'].config(state="normal")
        else:
            widgets['label'].config(text=f"None / {num_neurons}")
            widgets['prev_button'].config(state="disabled")
            widgets['next_button'].config(state="normal" if num_neurons > 0 else "disabled")
            widgets['deselect_button'].config(state="disabled")

    def _change_neuron_selection(self, layer_name: str, direction: int):
        """
        Handles clicks on the 'Previous' and 'Next' buttons.
        """
        num_neurons = self.layer_neuron_counts.get(layer_name, 0)
        if num_neurons == 0:
            return

        current_index = self.selected_neurons.get(layer_name)
        if current_index is None:
            new_index = 0 if direction > 0 else num_neurons - 1
        else:
            new_index = current_index + direction

        new_index = max(0, min(new_index, num_neurons - 1))

        if self.selected_neurons.get(layer_name) == new_index:
            return  # No change

        self.selected_neurons[layer_name] = new_index
        self._update_selector_display(layer_name)
        self._redraw_canvas()

    def _deselect_neuron(self, layer_name: str):
        """
        Handles clicks on the 'Clear' button.
        """
        if layer_name in self.selected_neurons:
            del self.selected_neurons[layer_name]
            self._update_selector_display(layer_name)
            self._redraw_canvas()

    def _redraw_canvas(self):
        """
        Clears and redraws the network visualization on the canvas
        using the last known data and current selection state.
        """
        if not self.last_data:
            return
            
        self.focus_set()
        xview_state = self.canvas.xview()
        yview_state = self.canvas.yview()

        try:
            threshold = self.edge_threshold_var.get()
        except (tk.TclError, ValueError):
            threshold = 0.03
            self.edge_threshold_var.set(threshold)

        def redraw_and_restore():
            # --- MODIFICATION: Pass state to drawer ---
            self.drawer.draw_network(self.last_data, threshold, self.state)
            self.canvas.scale("all", 0, 0, self.zoom_level, self.zoom_level)
            self.canvas.xview_moveto(xview_state[0])
            self.canvas.yview_moveto(yview_state[0])

        self.after(10, redraw_and_restore)


    def update_view(self, layers_data: list):
        """Updates the visualization with a list of layer data."""
        
        # We need to redraw if the data changes OR if the selection changes
        # The simplest way is to just redraw, but we can keep this check
        if self.last_data is layers_data:
             pass 

        self.last_data = layers_data
        # This is the line that was missing
        self._update_neuron_selectors(layers_data) 
        # And this one
        self._redraw_canvas()

