"""
Consolidated checkpoint management utilities.

Provides a unified CheckpointManager for saving/loading checkpoints in both
pickle and JSON formats.
"""

import json
import os
import pickle
from typing import Any


class CheckpointManager:
    """Manages checkpoints for long-running data processing tasks."""

    def __init__(self, checkpoint_dir: str = "."):
        """
        Initialize the checkpoint manager.

        Args:
            checkpoint_dir: Directory to store checkpoint files
        """
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def _get_path(self, filename: str) -> str:
        """Get the full path for a checkpoint file."""
        return os.path.join(self.checkpoint_dir, filename)

    def save_pickle(self, data: Any, filename: str = "checkpoint.pkl") -> None:
        """
        Save data to a pickle file.

        Args:
            data: Data to save
            filename: Name of the checkpoint file
        """
        path = self._get_path(filename)
        # Write to temp file first, then rename for atomicity
        temp_path = f"{path}.tmp"
        with open(temp_path, 'wb') as f:
            pickle.dump(data, f)
        os.replace(temp_path, path)

    def load_pickle(self, filename: str = "checkpoint.pkl", default: Any = None) -> Any:
        """
        Load data from a pickle file.

        Args:
            filename: Name of the checkpoint file
            default: Default value if file doesn't exist

        Returns:
            Loaded data or default value
        """
        path = self._get_path(filename)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
        return default if default is not None else set()

    def save_json(self, data: Any, filename: str, indent: int = 2) -> None:
        """
        Save data to a JSON file.

        Args:
            data: Data to save (must be JSON serializable)
            filename: Name of the checkpoint file
            indent: JSON indentation level
        """
        path = self._get_path(filename)
        # Write to temp file first, then rename for atomicity
        temp_path = f"{path}.tmp"
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
        os.replace(temp_path, path)

    def load_json(self, filename: str, default: Any = None) -> Any:
        """
        Load data from a JSON file.

        Args:
            filename: Name of the checkpoint file
            default: Default value if file doesn't exist

        Returns:
            Loaded data or default value
        """
        path = self._get_path(filename)
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except json.JSONDecodeError:
                print(f"Warning: Corrupted JSON file {filename}, using default")
                return default if default is not None else []
        return default if default is not None else []

    def append_json(self, data: list, filename: str, indent: int = 2) -> None:
        """
        Append data to an existing JSON array file.

        Args:
            data: List of items to append
            filename: Name of the JSON file
            indent: JSON indentation level
        """
        existing = self.load_json(filename, default=[])
        existing.extend(data)
        self.save_json(existing, filename, indent)

    def exists(self, filename: str) -> bool:
        """Check if a checkpoint file exists."""
        return os.path.exists(self._get_path(filename))

    def delete(self, filename: str) -> bool:
        """
        Delete a checkpoint file.

        Returns:
            True if file was deleted, False if it didn't exist
        """
        path = self._get_path(filename)
        if os.path.exists(path):
            os.remove(path)
            return True
        return False
