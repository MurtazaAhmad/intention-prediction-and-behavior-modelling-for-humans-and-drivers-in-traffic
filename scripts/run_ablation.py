"""
CLI: Run ablation study for one or more models.

Usage:
    python scripts/run_ablation.py --models lstm_concat multi_stream cross_attention --dataset pie
"""

import argparse
from pathlib import Path
from src.evaluation.ablation import run_ablation_study
from src.utils.logger import get_logger

MODEL_REGISTRY = {
    "lstm_baseline": ("results/checkpoints/lstm_baseline_best.pt", "configs/lstm_baseline.yaml"),
    "lstm_concat": ("results/checkpoints/lstm_concat_best.pt", "configs/lstm_concat.yaml"),
    "multi_stream": ("results/checkpoints/multi_stream_best.pt", "configs/multi_stream.yaml"),
    "cross_attention": ("results/checkpoints/cross_attention_best.pt", "configs/cross_attention.yaml"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Models to ablate",
    )
    parser.add_argument("--dataset", default="pie", choices=["pie", "jaad"])
    parser.add_argument("--output_dir", default="results/tables")
    args = parser.parse_args()

    logger = get_logger("run_ablation")

    for model_name in args.models:
        checkpoint_path, config_path = MODEL_REGISTRY[model_name]

        # Check if checkpoint exists
        if not Path(checkpoint_path).exists():
            logger.warning(f"Checkpoint not found: {checkpoint_path}, skipping {model_name}")
            continue

        logger.info(f"Running ablation for {model_name} on {args.dataset}...")
        df = run_ablation_study(
            model_name=model_name,
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            dataset=args.dataset,
            output_dir=args.output_dir,
        )

        logger.info(f"\nAblation results for {model_name}:")
        print(df)
        print()
