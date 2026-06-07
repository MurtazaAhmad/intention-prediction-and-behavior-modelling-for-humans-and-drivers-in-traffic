"""Time-To-Event (TTE) analysis: evaluate performance by prediction horizon."""
import torch
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from typing import Any

from src.data.dataset import CrossingDataset
from src.evaluation.metrics import compute_all_metrics
from src.utils.device import get_device
from src.utils.config import load_config

MODEL_REGISTRY = {
    "lstm_baseline": "src.models.lstm_baseline.LSTMBaseline",
    "lstm_concat": "src.models.lstm_concat.LSTMConcat",
    "multi_stream": "src.models.multi_stream.MultiStreamLSTM",
    "cross_attention": "src.models.cross_attention.CrossAttentionPredictor",
}


def load_model(model_name: str, config: dict):
    """Dynamically import and instantiate model."""
    import importlib
    import inspect

    module_path, class_name = MODEL_REGISTRY[model_name].rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)

    signature = inspect.signature(cls.__init__)
    model_kwargs = {
        key: value
        for key, value in config.items()
        if key in signature.parameters and key != "self"
    }
    return cls(**model_kwargs)


def get_tte_labels(dataset_path: str, tte_bins: list[int] = None) -> dict[int, list[int]]:
    """
    Load preprocessed samples and extract TTE values.

    Returns:
        {sample_idx: tte_value}
    """
    if tte_bins is None:
        tte_bins = [30, 45, 60, 90]

    with open(dataset_path, "rb") as f:
        samples = pickle.load(f)

    tte_map = {}
    for idx, sample in enumerate(samples):
        tte = sample.get("tte", 0)
        tte_map[idx] = tte

    return tte_map


def bin_by_tte(tte_values: dict[int, int], tte_bins: list[int]) -> dict[str, list[int]]:
    """
    Bin sample indices by TTE ranges.

    Args:
        tte_values: {idx: tte}
        tte_bins: [30, 45, 60, 90]

    Returns:
        {bin_name: [indices], ...}
        Bins: "TTE_0-30", "TTE_30-45", "TTE_45-60", "TTE_60-90", "TTE_90+"
    """
    bins = {
        f"TTE_0-{tte_bins[0]}": [],
        f"TTE_{tte_bins[0]}-{tte_bins[1]}": [],
        f"TTE_{tte_bins[1]}-{tte_bins[2]}": [],
        f"TTE_{tte_bins[2]}-{tte_bins[3]}": [],
        f"TTE_{tte_bins[3]}+": [],
    }

    for idx, tte in tte_values.items():
        if tte < tte_bins[0]:
            bins[f"TTE_0-{tte_bins[0]}"].append(idx)
        elif tte < tte_bins[1]:
            bins[f"TTE_{tte_bins[0]}-{tte_bins[1]}"].append(idx)
        elif tte < tte_bins[2]:
            bins[f"TTE_{tte_bins[1]}-{tte_bins[2]}"].append(idx)
        elif tte < tte_bins[3]:
            bins[f"TTE_{tte_bins[2]}-{tte_bins[3]}"].append(idx)
        else:
            bins[f"TTE_{tte_bins[3]}+"].append(idx)

    return bins


@torch.no_grad()
def evaluate_by_tte_bin(model, full_dataset, tte_bins_dict: dict[str, list[int]],
                        device, batch_size: int = 128) -> dict[str, dict[str, float]]:
    """
    Evaluate model separately for each TTE bin.

    Args:
        model: PyTorch model
        full_dataset: CrossingDataset
        tte_bins_dict: {bin_name: [indices]}
        device: torch.device
        batch_size: batch size for evaluation

    Returns:
        {bin_name: metrics_dict}
    """
    model.eval()
    results = {}

    for bin_name, indices in tte_bins_dict.items():
        if len(indices) == 0:
            continue

        # Create subset dataset
        from torch.utils.data import Subset
        subset_dataset = Subset(full_dataset, indices)
        loader = DataLoader(subset_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=torch.cuda.is_available())

        # Evaluate on this bin
        all_logits = []
        all_labels = []
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(
                bb_seq=batch["bb_seq"],
                ego_speed_seq=batch["ego_speed_seq"],
                context=batch["context"],
                action_seq=batch["action_seq"],
            )
            all_logits.append(torch.sigmoid(logits).cpu())
            all_labels.append(batch["label"].cpu())

        probs = torch.cat(all_logits).numpy()
        labels = torch.cat(all_labels).numpy()
        metrics = compute_all_metrics(probs, labels)
        metrics["count"] = len(indices)
        results[bin_name] = metrics

    return results


def run_tte_analysis(model_name: str, checkpoint_path: str, config_path: str,
                     dataset: str = "pie", batch_size: int = 128,
                     output_dir: str = "results/tables",
                     tte_bins: list[int] = None) -> pd.DataFrame:
    """
    Run TTE analysis for a single model.

    Returns dataframe with rows = TTE bins, columns = metrics.
    """
    if tte_bins is None:
        tte_bins = [30, 45, 60, 90]

    device = get_device()

    # Load config and model
    config = load_config(config_path)
    model = load_model(model_name, config)
    model.to(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    # Load test data
    test_path = f"data/processed/{dataset}_test.pkl"
    test_dataset = CrossingDataset(test_path)

    # Extract TTE values and bin
    tte_values = get_tte_labels(test_path, tte_bins)
    tte_bins_dict = bin_by_tte(tte_values, tte_bins)

    # Evaluate by bin
    results = evaluate_by_tte_bin(model, test_dataset, tte_bins_dict, device, batch_size)

    # Convert to dataframe
    df = pd.DataFrame(results).T
    df.index.name = "tte_bin"

    # Save
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_dir) / f"tte_analysis_{model_name}_{dataset}.csv"
    df.to_csv(output_path)

    return df
