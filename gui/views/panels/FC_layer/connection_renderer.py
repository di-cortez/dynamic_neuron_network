"""Connection rendering utilities for FC explorer."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple, Dict

import numpy as np

from .layout_utils import compute_weight_label_size

__all__ = ["ConnectionRenderer"]

Coords = Sequence[Tuple[float, float]]


def _to_numpy(matrix) -> Optional[np.ndarray]:
    if matrix is None:
        return None
    tensor = matrix
    if hasattr(tensor, "detach"):
        tensor = tensor.detach()
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    return np.asarray(tensor, dtype=float)


def _estimate_spacing(coords: Coords) -> float:
    if len(coords) < 2:
        return 0.0
    diffs = [abs(coords[i + 1][1] - coords[i][1]) for i in range(len(coords) - 1)]
    return float(np.mean(diffs)) if diffs else 0.0

def _get_color_from_activation(activation: float, max_abs_activation: float) -> str:
    """
    Calculates a color blended with white based on activation value.
    - Positive activations are blue, negative are red.
    - Magnitude determines opacity (closer to 0 is more transparent/white).
    """
    if max_abs_activation < 1e-9:
        return "#EAEAEA"  # A light grey for near-zero activations

    # Normalize the activation magnitude to a value between 0 and 1
    opacity = min(1.0, abs(activation) / max_abs_activation)

    # Apply a power curve (gamma correction) to make faint activations more visible
    opacity = opacity**0.6

    # Define base colors for blending
    bg_r, bg_g, bg_b = 255, 255, 255  # White background

    if activation >= 0:
        # Target color: A pleasant, non-jarring blue
        fg_r, fg_g, fg_b = 0, 100, 255
    else:
        # Target color: A clear, but not overly aggressive red
        fg_r, fg_g, fg_b = 255, 50, 50

    # Linearly blend the foreground color with the white background
    r = int(fg_r * opacity + bg_r * (1 - opacity))
    g = int(fg_g * opacity + bg_g * (1 - opacity))
    b = int(fg_b * opacity + bg_b * (1 - opacity))

    return f"#{r:02x}{g:02x}{b:02x}"

class ConnectionRenderer:
    """Draws weight connections between consecutive FC layers."""

    def __init__(self, canvas, edge_threshold: float):
        self.canvas = canvas
        self.edge_threshold = edge_threshold

    def draw_pair(
        self,
        coords1: Coords,
        coords2: Coords,
        weights,
        idx1: Sequence[int],
        idx2: Sequence[int],
        name1: str,
        name2: str,
        selected_neurons: dict[str, int],
        activations1: Iterable[float],
    ) -> None:
        if not coords1 or not coords2:
            return

        weight_matrix = _to_numpy(weights)
        if weight_matrix is None:
            return

        weight_matrix = weight_matrix.T
        if idx1.any() and idx2.any():
            weight_matrix = weight_matrix[np.ix_(idx1, idx2)]

        if weight_matrix.shape != (len(coords1), len(coords2)):
            return

        activations_np = np.asarray(list(activations1))
        if activations_np.size == 0:
            return
        activation_flow_matrix = activations_np[:, np.newaxis] * weight_matrix
        max_abs_flow = np.max(np.abs(activation_flow_matrix))
        max_abs_weight = np.max(np.abs(weight_matrix))
        if max_abs_weight < 1e-9:
             return

        sel_name1 = selected_neurons.get(name1)
        sel_name2 = selected_neurons.get(name2)
        is_any_selected = sel_name1 is not None or sel_name2 is not None

        canvas_h = self.canvas.winfo_height()
        spacing = _estimate_spacing(coords2)

        base_font_size = compute_weight_label_size(canvas_h, spacing, None)
        # Keep track of the last y-coordinate where text was drawn
        last_text_y = -float('inf')
        # max_abs_activation = np.max(np.abs(activations_np)) if activations_np.size > 0 else 0.0

        for i, (x1, y1) in enumerate(coords1):
            if is_any_selected and sel_name1 is not None and sel_name1 != i:
                continue
            
            # activation_value = activations_np[i]
            # color = _get_color_from_activation(activation_value, max_abs_activation)

            for j, (x2, y2) in enumerate(coords2):
                if is_any_selected and sel_name2 is not None and sel_name2 != j:
                    continue

                weight = weight_matrix[i, j]

                norm_weight = weight / max_abs_weight
                if abs(norm_weight) <= self.edge_threshold:
                    continue

                activation_flow = activation_flow_matrix[i, j]
                color = _get_color_from_activation(activation_flow, max_abs_flow)

                highlighted = (sel_name1 == i) or (sel_name2 == j)

                thickness = (1.5 + abs(norm_weight) * 4.0) if highlighted else (0.5 + abs(norm_weight) * 2.0)

                self.canvas.create_line(x1, y1, x2, y2, fill=color, width=thickness, tags="network_item")

                if highlighted:

                    font_size = compute_weight_label_size(canvas_h, spacing, norm_weight)
                    mid_x = x1 + 0.6 * (x2 - x1)
                    mid_y = y1 + 0.6 * (y2 - y1)

                    if abs(activation_flow) >= 0.005:
                        font_size = compute_weight_label_size(canvas_h, spacing, norm_weight)
                        mid_x = x1 + 0.6 * (x2 - x1)
                        mid_y = y1 + 0.6 * (y2 - y1)
                        
                        self.canvas.create_text(
                            mid_x,
                            mid_y,
                            text=f"{activation_flow:.2f}", # Format to 2 decimal places
                            font=("", font_size, "bold"),
                            fill="#00008B", # Dark blue for text
                            tags="network_item",
                        )
