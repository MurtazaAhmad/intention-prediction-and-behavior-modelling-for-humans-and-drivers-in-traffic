"""
CLI: Run cross-dataset evaluation.

Evaluates models trained on one dataset against another.

Usage:
    python scripts/cross_dataset_eval.py --models cross_attention lstm_concat --train_dataset pie --test_dataset jaad
"""

import argparse
from pathlib import Path
from src.evaluation.cross_dataset import run_cross_dataset_eval
from src.utils.logger import get_logger

MODEL_REGISTRY = {
    "lstm_baseline": ("results/checkpoints/lstm_baseline_best.pt", "configs/lstm_baseline.yaml"),
    "lstm_concat": ("results/checkpoints/lstm_concat_best.pt", "configs/lstm_concat.yaml"),
    "multi_stream": ("results/checkpoints/multi_stream_best.pt", "configs/multi_stream.yaml"),
    "cross_attention": ("results/checkpoints/cross_attention_best.pt", "configs/cross_attention.yaml"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run cross-dataset evaluation")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Models to evaluate",
    )
    parser.add_argument("--train_dataset", default="pie", choices=["pie", "jaad"])
    parser.add_argument("--test_dataset", default="jaad", choices=["pie", "jaad"])
    parser.add_argument("--output_dir", default="results/tables")
    args = parser.parse_args()

    logger = get_logger("cross_dataset_eval")

    for model_name in args.models:
        checkpoint_path, config_path = MODEL_REGISTRY[model_name]

        if not Path(checkpoint_path).exists():
            logger.warning(f"Checkpoint not found: {checkpoint_path}, skipping {model_name}")
            continue

        logger.info(
            f"Evaluating {model_name} trained on {args.train_dataset} "
            f"on {args.test_dataset}..."
        )

        results = run_cross_dataset_eval(
            model_name=model_name,
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            train_dataset=args.train_dataset,
            test_dataset=args.test_dataset,
            output_dir=args.output_dir,
        )

        logger.info(f"\nResults for {model_name}:")
        for dataset, metrics in results.items():
            if "generalization" not in dataset:
                logger.info(f"  {dataset}:")
                for metric, value in metrics.items():
                    logger.info(f"    {metric}: {value:.4f}")

        if "generalization_gap_f1" in results:
            logger.info(f"  Generalization Gap (F1): {results['generalization_gap_f1']:.4f}")
        print()
