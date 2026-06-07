"""PyTorch Dataset for crossing intention prediction."""
import pickle
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from typing import Any

class CrossingDataset(Dataset):
    """
    Loads preprocessed .pkl file and returns tensors.
    """
    def __init__(self, pkl_path: str):
        self.pkl_path = Path(pkl_path)
        with open(self.pkl_path, "rb") as f:
            self.samples: list[dict[str, Any]] = pickle.load(f)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        # Convert numpy arrays from the pickle into PyTorch tensors.
        # The dataset always returns a dict of tensors to be used by DataLoader.
        return {
            "bb_seq": torch.tensor(s["bb_seq"], dtype=torch.float32),
            "ego_speed_seq": torch.tensor(s["ego_speed_seq"], dtype=torch.float32),
            "context": torch.tensor(s["context"], dtype=torch.float32),
            "action_seq": torch.tensor(s["action_seq"], dtype=torch.float32),
            "label": torch.tensor([s["label"]], dtype=torch.float32),
        }

    def get_label_distribution(self) -> dict[str, int]:
        # Provide a simple class distribution summary for sanity checks.
        labels = [s["label"] for s in self.samples]
        return {"crossing": int(sum(labels)), "not_crossing": int(len(labels) - sum(labels))}
