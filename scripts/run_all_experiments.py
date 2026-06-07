"""
CLI: Run all experiments and generate results.

This script orchestrates:
1. Evaluation on test sets (already done in evaluate.py)
2. Ablation studies for interaction-aware models
3. TTE analysis
4. Cross-dataset evaluation
5. Generate all visualizations

Usage:
    python scripts/run_all_experiments.py --dataset pie
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.ablation import run_ablation_study
from src.evaluation.tte_analysis import run_tte_analysis
from src.evaluation.cross_dataset import run_cross_dataset_eval
from src.evaluation.visualisation import (
    plot_ablation_heatmap,
    plot_tte_curves,
    plot_cross_dataset_comparison,
    create_summary_table,
)
from src.utils.logger import get_logger

MODEL_REGISTRY = {
    "lstm_baseline": ("results/checkpoints/lstm_baseline_best.pt", "configs/lstm_baseline.yaml"),
    "lstm_concat": ("results/checkpoints/lstm_concat_best.pt", "configs/lstm_concat.yaml"),
    "multi_stream": ("results/checkpoints/multi_stream_best.pt", "configs/multi_stream.yaml"),
    "cross_attention": ("results/checkpoints/cross_attention_best.pt", "configs/cross_attention.yaml"),
}

INTERACTION_AWARE = ["lstm_concat", "multi_stream", "cross_attention"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all experiments and generate results")
    parser.add_argument("--dataset", default="pie", choices=["pie", "jaad"])
    parser.add_argument("--no_ablation", action="store_true", help="Skip ablation studies")
    parser.add_argument("--no_tte", action="store_true", help="Skip TTE analysis")
    parser.add_argument("--no_cross_dataset", action="store_true", help="Skip cross-dataset eval")
    parser.add_argument("--output_dir", default="results/tables")
    parser.add_argument("--figure_dir", default="results/figures")
    args = parser.parse_args()

    logger = get_logger("run_all_experiments")
    logger.info(f"Running all experiments on {args.dataset} dataset...")

    # === ABLATION STUDIES ===
    if not args.no_ablation:
        logger.info("\n=== ABLATION STUDIES ===")
        for model_name in INTERACTION_AWARE:
            checkpoint_path, config_path = MODEL_REGISTRY[model_name]
            if not Path(checkpoint_path).exists():
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
                continue

            logger.info(f"Ablating {model_name}...")
            try:
                df = run_ablation_study(
                    model_name=model_name,
                    checkpoint_path=checkpoint_path,
                    config_path=config_path,
                    dataset=args.dataset,
                    output_dir=args.output_dir,
                )
                logger.info(f"Ablation results saved to {args.output_dir}/ablation_{model_name}_{args.dataset}.csv")

                # Plot ablation heatmap
                csv_path = f"{args.output_dir}/ablation_{model_name}_{args.dataset}.csv"
                plot_ablation_heatmap(csv_path, metric="f1", output_dir=args.figure_dir)
                logger.info(f"Ablation heatmap saved to {args.figure_dir}/ablation_{model_name}.png")
            except Exception as e:
                logger.error(f"Error ablating {model_name}: {e}")

    # === TTE ANALYSIS ===
    if not args.no_tte:
        logger.info("\n=== TTE ANALYSIS ===")
        tte_csv_paths = {}
        for model_name in list(MODEL_REGISTRY.keys()):
            checkpoint_path, config_path = MODEL_REGISTRY[model_name]
            if not Path(checkpoint_path).exists():
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
                continue

            logger.info(f"Running TTE analysis for {model_name}...")
            try:
                df = run_tte_analysis(
                    model_name=model_name,
                    checkpoint_path=checkpoint_path,
                    config_path=config_path,
                    dataset=args.dataset,
                    output_dir=args.output_dir,
                )
                csv_path = f"{args.output_dir}/tte_analysis_{model_name}_{args.dataset}.csv"
                tte_csv_paths[model_name] = csv_path
                logger.info(f"TTE analysis saved to {csv_path}")
            except Exception as e:
                logger.error(f"Error running TTE analysis for {model_name}: {e}")

        # Plot TTE curves
        if tte_csv_paths:
            try:
                plot_tte_curves(tte_csv_paths, metric="f1", output_dir=args.figure_dir)
                logger.info(f"TTE curves saved to {args.figure_dir}/tte_curves.png")
            except Exception as e:
                logger.error(f"Error plotting TTE curves: {e}")

    # === CROSS-DATASET EVALUATION ===
    if not args.no_cross_dataset and args.dataset == "pie":
        logger.info("\n=== CROSS-DATASET EVALUATION (PIE → JAAD) ===")
        cross_csv_paths = {}
        for model_name in list(MODEL_REGISTRY.keys()):
            checkpoint_path, config_path = MODEL_REGISTRY[model_name]
            if not Path(checkpoint_path).exists():
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
                continue

            logger.info(f"Evaluating {model_name} on JAAD...")
            try:
                results = run_cross_dataset_eval(
                    model_name=model_name,
                    checkpoint_path=checkpoint_path,
                    config_path=config_path,
                    train_dataset="pie",
                    test_dataset="jaad",
                    output_dir=args.output_dir,
                )
                csv_path = f"{args.output_dir}/cross_dataset_{model_name}.csv"
                cross_csv_paths[model_name] = csv_path
                logger.info(f"Cross-dataset results saved to {csv_path}")
                logger.info(f"  Generalization gap: {results.get('generalization_gap_f1', 'N/A'):.4f}")
            except Exception as e:
                logger.error(f"Error evaluating {model_name} on JAAD: {e}")

        # Plot cross-dataset comparison
        if cross_csv_paths:
            try:
                plot_cross_dataset_comparison(cross_csv_paths, output_dir=args.figure_dir)
                logger.info(f"Cross-dataset comparison saved to {args.figure_dir}/cross_dataset.png")
            except Exception as e:
                logger.error(f"Error plotting cross-dataset comparison: {e}")

    logger.info("\n=== DONE ===")
    logger.info(f"Results saved to {args.output_dir}/")
    logger.info(f"Figures saved to {args.figure_dir}/")
