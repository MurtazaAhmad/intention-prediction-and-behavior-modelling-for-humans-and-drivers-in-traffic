"""CLI entry point for training crossing intention prediction models.

This script loads a YAML config, instantiates the selected model, loads
preprocessed dataset files, and runs training with the shared Trainer.

Usage:
    python scripts/train.py --model lstm_baseline --config configs/lstm_baseline.yaml --dataset pie
"""
import argparse
import importlib
import inspect
import torch
from torch.utils.data import DataLoader
from src.utils.config import load_config
from src.utils.seed import seed_everything
from src.data.dataset import CrossingDataset

MODEL_REGISTRY = {
    "lstm_baseline": "src.models.lstm_baseline.LSTMBaseline",
    "lstm_concat": "src.models.lstm_concat.LSTMConcat",
    "multi_stream": "src.models.multi_stream.MultiStreamLSTM",
    "cross_attention": "src.models.cross_attention.CrossAttentionPredictor",
}


def load_model(model_name: str, config: dict) -> object:
    """
    Dynamically import and instantiate the selected model.

    Only constructor arguments that match the model signature are passed.
    """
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a crossing intention model")
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--config", required=True, help="Path to model YAML config")
    parser.add_argument("--dataset", default="pie", choices=["pie", "jaad"],
                        help="Dataset to train on (uses preprocessed pickle files)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size from config")
    parser.add_argument("--num_workers", type=int, default=None,
                        help="Override number of DataLoader workers")
    parser.add_argument("--ablate_ego", action="store_true",
                        help="Disable ego speed input during training/evaluation")
    parser.add_argument("--ablate_action", action="store_true",
                        help="Disable pedestrian action input during training/evaluation")
    parser.add_argument("--ablate_context", action="store_true",
                        help="Disable static context input during training/evaluation")
    args = parser.parse_args()

    config = load_config(args.config)
    config["ablate_ego"] = args.ablate_ego
    config["ablate_action"] = args.ablate_action
    config["ablate_context"] = args.ablate_context
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers

    # Generate unique model/checkpoint name for ablation runs
    checkpoint_name = args.model
    suffixes = []
    if args.ablate_ego:
        suffixes.append("noego")
    if args.ablate_action:
        suffixes.append("noaction")
    if args.ablate_context:
        suffixes.append("nocontext")
    if suffixes:
        checkpoint_name = f"{checkpoint_name}_" + "_".join(suffixes)

    # Use a clean model config for instantiation, but keep the ablation-aware
    # name for checkpoint saving.
    model_config = {k: v for k, v in config.items() if k != "model"}
    model = load_model(args.model, model_config)
    print(f"Instantiated model: {args.model} ({model.count_parameters():,} params)")

    config["model"] = checkpoint_name

    # Set random seed for reproducibility
    seed_everything(config.get("seed", 42))

    # Build datasets and loaders
    train_path = f"data/processed/{args.dataset}_train.pkl"
    val_path = f"data/processed/{args.dataset}_val.pkl"

    train_dataset = CrossingDataset(train_path)
    val_dataset = CrossingDataset(val_path)

    print(f"Training dataset: {train_path} ({len(train_dataset)} samples)")
    print(f"Validation dataset: {val_path} ({len(val_dataset)} samples)")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 128),
        shuffle=True,
        num_workers=config.get("num_workers", 4),
        pin_memory=True if torch.cuda.is_available() else False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("batch_size", 128),
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        pin_memory=True if torch.cuda.is_available() else False,
    )

    model = load_model(args.model, config)
    print(f"Instantiated model: {args.model} ({model.count_parameters():,} params)")

    from src.training.trainer import Trainer

    config["model"] = args.model
    trainer = Trainer(model, config)
    best_metrics = trainer.fit(train_loader, val_loader)

    print("\nTraining complete. Best validation metrics:")
    for key, value in best_metrics.items():
        print(f"  {key}: {value:.4f}")
