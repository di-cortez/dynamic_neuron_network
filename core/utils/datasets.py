"""Dataset discovery and metadata utilities."""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Dict, List, Set


def find_datasets(base_path: str = "trained_models") -> List[str]:
    """
    Return dataset directories under ``base_path`` (non-hidden, non-files).
    Only keeps directories that look like a dataset (images.zip + labels.zip).
    """
    base_dir = Path(base_path)
    if not base_dir.exists():
        return []

    excluded_dirs: Set[str] = {'__pycache__', '.git', '.venv'}
    dataset_dirs = []
    for entry in base_dir.iterdir():
        if not entry.is_dir() or entry.name in excluded_dirs:
            continue
        if (entry / "images.zip").exists() and (entry / "labels.zip").exists():
            dataset_dirs.append(str(entry))

    return sorted(dataset_dirs)


def find_models_in_dataset(dataset_path: str) -> List[str]:
    """
    Return absolute paths to ``.pth`` files inside ``dataset_path`` (recursively),
    since checkpoints now live in nested ``model_<timestamp>/`` folders.
    """
    pattern = os.path.join(dataset_path, "**", "*.pth")
    return sorted(glob.glob(pattern, recursive=True))


def load_class_map(dataset_path: str, filename: str = "shape_ids.txt") -> Dict[int, str]:
    """Load ``shape_ids`` mappings from the provided dataset directory."""
    mapping: Dict[int, str] = {}
    file_path = os.path.join(dataset_path, filename)
    if not os.path.exists(file_path):
        return mapping

    with open(file_path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(":")
            if len(parts) == 2:
                try:
                    mapping[int(parts[0])] = parts[1].strip()
                except ValueError:
                    continue
    return mapping
