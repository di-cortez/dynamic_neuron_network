# output_icons.py
"""Helper utilities to load pre-rendered shape icons for the FC output layer."""
from __future__ import annotations

# Path from pathlib for filesystem-safe path handling.
from pathlib import Path
from typing import Dict

from PIL import Image, ImageTk

# --- MODIFICATION ---
# Removed the fragile 'try...except ImportError'
# We are hardcoding the mapping from shape name (filename) to class index (neuron index).
# This ensures the icons are correctly mapped to the output neurons.
SHAPE_IDS = {
    'ellipse': 0,
    'rectangle': 1,
    'rhombus': 2,
    'star': 3,
    'triangle': 4,
    'crescent': 5,
}
# --------------------


_DEFAULT_ICON_SIZE = 34

class OutputIconFactory:
    """Pre-loads and resizes Tkinter PhotoImages for each output class from a directory."""

    def __init__(
        self,
        icon_dir_path: str | Path,
        icon_size: int = _DEFAULT_ICON_SIZE
    ):
        """
        Initializes the factory by loading icons from a specified directory.

        Args:
            icon_dir_path: The file path to the directory containing
                           pre-rendered icon images (e.g., "circle.png").
            icon_size: The target size (width/height) to resize all icons to.
        """
        self.icon_dir_path = Path(icon_dir_path)
        self.icon_size = icon_size
        self._icons: Dict[int, ImageTk.PhotoImage] = {}
        self._icons_by_name: Dict[str, ImageTk.PhotoImage] = {}
        self._build_icons()

    def get_by_index(self, class_index: int) -> ImageTk.PhotoImage | None:
        """Return the PhotoImage that represents the given class index."""
        return self._icons.get(class_index)

    def get_by_name(self, class_name: str) -> ImageTk.PhotoImage | None:
        """Return the PhotoImage for a class label."""
        return self._icons_by_name.get(class_name)

    def _build_icons(self) -> None:
        """
        Scans the icon directory, loads, and resizes each image.
        
        It uses the filename stem (e.g., 'circle' from 'circle.png')
        as the 'shape_name'.
        """
        if not self.icon_dir_path.is_dir():
            print(f"Error: Icon directory not found: {self.icon_dir_path}")
            return

        supported_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".gif"}

        for image_file in self.icon_dir_path.iterdir():
            if image_file.suffix.lower() not in supported_extensions:
                continue

            # Use the filename without extension (e.g., "circle") as the name
            shape_name = image_file.stem

            try:
                # Open, resize, and convert to PhotoImage
                with Image.open(image_file) as pil_image:
                    # Ensure resizing is high quality
                    resized_image = pil_image.resize(
                        (self.icon_size, self.icon_size), Image.LANCZOS
                    )
                    photo = ImageTk.PhotoImage(resized_image)

                # Store by name
                self._icons_by_name[shape_name] = photo

                # Store by index, if we have a mapping for this name
                class_index = SHAPE_IDS.get(shape_name)
                if class_index is not None:
                    # print(f"Icon Loaded: {shape_name} -> index {class_index}") # Added for debugging
                    self._icons[class_index] = photo
                else:
                    print(f"Warning: Icon file '{shape_name}' found but not in SHAPE_IDS map.")


            except Exception as e:
                print(f"Error loading icon {image_file.name}: {e}")


__all__ = ["OutputIconFactory"]
