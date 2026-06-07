"""
Evaluate a trained model on test set.

Usage:
    python scripts/evaluate.py --checkpoint results/checkpoints/lstm_baseline_best.pt --model lstm_baseline --dataset pie --config configs/lstm_baseline.yaml
"""

import argparse
import json
import torch
from pathlib import Path
from torch.utils.data import DataLoader
import sys

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import CrossingDataset
from src.evaluation.metrics import compute_all_metrics
from src.utils.device import get_device
from src.utils.config import load_config
from src.utils.logger import get_logger

# Model registry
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

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")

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
def evaluate(model, test_loader, device, ablate_ego=False, ablate_action=False, ablate_context=False):
    """Evaluate model on test set."""
    model.eval()
    all_logits = []
    all_labels = []
    
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        
        logits = model(
            bb_seq=batch["bb_seq"],
            ego_speed_seq=None if ablate_ego else batch["ego_speed_seq"],
            context=None if ablate_context else batch["context"],
            action_seq=None if ablate_action else batch["action_seq"],
        )
        
        all_logits.append(torch.sigmoid(logits).cpu())
        all_labels.append(batch["label"].cpu())
    
    probs = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    metrics = compute_all_metrics(probs, labels)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model on test set")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--config", required=True, help="Path to model config")
    parser.add_argument("--dataset", default="pie", choices=["pie", "jaad"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--ablate_ego", action="store_true")
    parser.add_argument("--ablate_action", action="store_true")
    parser.add_argument("--ablate_context", action="store_true")
    parser.add_argument("--output", default="results/test_metrics.json",
                        help="Output JSON file for results")
    args = parser.parse_args()
    
    logger = get_logger("evaluate")
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Load config
    config = load_config(args.config)
    
    # Load test dataset
    test_path = f"data/processed/{args.dataset}_test.pkl"
    test_dataset = CrossingDataset(test_path)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True if torch.cuda.is_available() else False)
    
    logger.info(f"Test dataset: {test_path} ({len(test_dataset)} samples)")
    
    # Load model
    model = load_model(args.model, config)
    model.to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    logger.info(f"Loaded checkpoint from {args.checkpoint}")
    logger.info(f"Model: {args.model} ({model.count_parameters():,} params)")
    
    # Evaluate
    logger.info("Evaluating on test set...")
    metrics = evaluate(model, test_loader, device,
                      ablate_ego=args.ablate_ego,
                      ablate_action=args.ablate_action,
                      ablate_context=args.ablate_context)
    
    # Build result dict
    ablation_suffix = ""
    if args.ablate_ego:
        ablation_suffix += "_noego"
    if args.ablate_action:
        ablation_suffix += "_noaction"
    if args.ablate_context:
        ablation_suffix += "_nocontext"
    
    result = {
        "model": args.model + ablation_suffix,
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "metrics": metrics,
    }
    
    # Log results
    logger.info(f"Test Metrics:")
    for key, val in metrics.items():
        logger.info(f"  {key}: {val:.4f}")
    
    # Save results
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results_list = []
    if Path(args.output).exists():
        with open(args.output) as f:
            results_list = json.load(f)
    results_list.append(result)
    with open(args.output, "w") as f:
        json.dump(results_list, f, indent=2)
    logger.info(f"Saved results to {args.output}")
