"""
Collect and compare all model results.

Reads validation metrics from training logs and generates a comparison table.
Also can be extended to include test metrics from evaluate.py runs.

Usage:
    python scripts/collect_results.py --output results/comparison_table.csv
"""

import argparse
import json
import torch
from pathlib import Path
from datetime import datetime
import re
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import get_logger

logger = get_logger("collect_results")


def extract_metrics_from_checkpoint(checkpoint_path):
    """Extract validation metrics from checkpoint."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        val_metric = checkpoint.get("val_metric", None)
        epoch = checkpoint.get("epoch", None)
        return {"val_metric": val_metric, "epoch": epoch}
    except Exception as e:
        logger.warning(f"Could not extract metrics from {checkpoint_path}: {e}")
        return None


def list_all_checkpoints(checkpoint_dir="results/checkpoints"):
    """Find all checkpoint files."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = {}
    for pt_file in checkpoint_dir.glob("*_best.pt"):
        name = pt_file.stem.replace("_best", "")
        checkpoints[name] = pt_file
    return checkpoints


def collect_validation_metrics():
    """Collect validation metrics from all checkpoints."""
    checkpoints = list_all_checkpoints()
    results = {}
    
    logger.info(f"Found {len(checkpoints)} checkpoints")
    
    for name, path in sorted(checkpoints.items()):
        logger.info(f"Processing {name}...")
        metrics = extract_metrics_from_checkpoint(path)
        if metrics:
            results[name] = metrics
            logger.info(f"  Validation F1: {metrics.get('val_metric', 'N/A'):.4f} @ epoch {metrics.get('epoch', 'N/A')}")
        else:
            logger.warning(f"  Could not extract metrics from {name}")
    
    return results


def print_validation_summary(results):
    """Print validation metrics summary."""
    print("\n" + "="*60)
    print("VALIDATION METRICS SUMMARY")
    print("="*60)
    
    for model_name in sorted(results.keys()):
        metrics = results[model_name]
        val_f1 = metrics.get("val_metric", None)
        epoch = metrics.get("epoch", None)
        if val_f1 is not None:
            print(f"{model_name:40s} F1={val_f1:.4f} @ epoch {epoch}")
    
    print("="*60 + "\n")


def save_validation_metrics_json(results, output_path="results/validation_metrics.json"):
    """Save validation metrics to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    formatted_results = {}
    for name, metrics in results.items():
        formatted_results[name] = {
            "val_f1": float(metrics.get("val_metric", 0.0)),
            "best_epoch": int(metrics.get("epoch", 0)),
        }
    
    with open(output_path, "w") as f:
        json.dump(formatted_results, f, indent=2)
    logger.info(f"Saved validation metrics to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default="results/checkpoints")
    parser.add_argument("--output", default="results/validation_metrics.json")
    args = parser.parse_args()
    
    results = collect_validation_metrics()
    print_validation_summary(results)
    save_validation_metrics_json(results, args.output)
