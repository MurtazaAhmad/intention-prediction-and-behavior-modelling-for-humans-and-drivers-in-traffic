"""Ablation study: measure feature importance by removing modalities."""
import torch
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader
from typing import Any
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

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


@torch.no_grad()
def evaluate_with_ablation(model, test_loader, device, ablations):
    """
    Evaluate model with different feature ablations.

    Args:
        model: PyTorch model
        test_loader: DataLoader for test set
        device: torch.device
        ablations: dict of ablation_name -> ablation_config dict
                  ablation_config has keys: ablate_ego, ablate_action, ablate_context

    Returns:
        dict of ablation_name -> metrics dict
    """
    model.eval()
    results = {}

    for ablation_name, ablation_config in ablations.items():
        all_logits = []
        all_labels = []

        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            logits = model(
                bb_seq=batch["bb_seq"],
                ego_speed_seq=None if ablation_config.get("ablate_ego") else batch["ego_speed_seq"],
                context=None if ablation_config.get("ablate_context") else batch["context"],
                action_seq=None if ablation_config.get("ablate_action") else batch["action_seq"],
            )

            all_logits.append(torch.sigmoid(logits).cpu())
            all_labels.append(batch["label"].cpu())

        probs = torch.cat(all_logits).numpy()
        labels = torch.cat(all_labels).numpy()
        metrics = compute_all_metrics(probs, labels)
        results[ablation_name] = metrics

    return results


def run_ablation_study(model_name: str, checkpoint_path: str, config_path: str,
                       dataset: str = "pie", batch_size: int = 128,
                       output_dir: str = "results/tables") -> dict[str, Any]:
    """
    Run full ablation study for a single model.

    Returns a dataframe with rows = ablation condition, columns = metrics.
    """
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
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=torch.cuda.is_available())

    # Define ablations
    ablations = {
        "full": {},
        "no_ego": {"ablate_ego": True},
        "no_context": {"ablate_context": True},
        "no_action": {"ablate_action": True},
        "only_bb": {"ablate_ego": True, "ablate_context": True, "ablate_action": True},
    }

    # Run ablations
    results = evaluate_with_ablation(model, test_loader, device, ablations)

    # Convert to dataframe
    df = pd.DataFrame(results).T
    df.index.name = "ablation"

    # Save
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_dir) / f"ablation_{model_name}_{dataset}.csv"
    df.to_csv(output_path)

    return df


def compute_ablation_deltas(full_metrics: dict, ablated_metrics: dict,
                             metric_name: str = "f1") -> dict[str, float]:
    """
    Compute metric deltas from full model.

    Returns:
        {ablation_name: metric_delta}
        Negative delta means that ablation hurt performance.
    """
    full_score = full_metrics[metric_name]
    deltas = {}

    for ablation_name, metrics in ablated_metrics.items():
        if ablation_name == "full":
            continue
        delta = metrics[metric_name] - full_score
        deltas[ablation_name] = delta

    return deltas
