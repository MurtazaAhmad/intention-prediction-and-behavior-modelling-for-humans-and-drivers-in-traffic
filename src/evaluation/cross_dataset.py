"""Cross-dataset evaluation: test PIE-trained models on JAAD."""
import torch
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader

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
def evaluate_on_dataset(model, test_loader, device) -> dict[str, float]:
    """Evaluate model on a test dataset."""
    model.eval()
    all_logits = []
    all_labels = []

    for batch in test_loader:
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
    return metrics


def run_cross_dataset_eval(model_name: str, checkpoint_path: str, config_path: str,
                           train_dataset: str = "pie", test_dataset: str = "jaad",
                           batch_size: int = 128,
                           output_dir: str = "results/tables") -> dict[str, dict]:
    """
    Evaluate a model trained on train_dataset on test_dataset.

    Returns dict with keys for each dataset containing metrics.
    """
    device = get_device()

    # Load config and model
    config = load_config(config_path)
    model = load_model(model_name, config)
    model.to(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    results = {}

    # Evaluate on both datasets for comparison
    for dataset in [train_dataset, test_dataset]:
        test_path = f"data/processed/{dataset}_test.pkl"
        test_dataset_obj = CrossingDataset(test_path)
        test_loader = DataLoader(test_dataset_obj, batch_size=batch_size, shuffle=False,
                                num_workers=0, pin_memory=torch.cuda.is_available())

        metrics = evaluate_on_dataset(model, test_loader, device)
        results[f"{dataset}_test"] = metrics

    # Compute delta (generalization gap)
    train_f1 = results[f"{train_dataset}_test"]["f1"]
    test_f1 = results[f"{test_dataset}_test"]["f1"]
    results["generalization_gap_f1"] = train_f1 - test_f1

    # Save
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_dir) / f"cross_dataset_{model_name}.csv"

    df = pd.DataFrame(results)
    df.to_csv(output_path)

    return results
