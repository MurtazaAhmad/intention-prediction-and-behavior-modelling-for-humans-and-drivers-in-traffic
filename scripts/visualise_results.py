"""
Generate visualizations for model comparison and ablation analysis.

Requires matplotlib and seaborn.

Usage:
    python scripts/visualise_results.py --output_dir results/figures
"""

import argparse
import json
import torch
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib and seaborn not installed. Install with:")
    print("  pip install matplotlib seaborn")


def extract_metrics_from_checkpoint(checkpoint_path):
    """Extract validation metrics from checkpoint."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        return {
            "f1": checkpoint.get("val_metric", 0.0),
            "epoch": checkpoint.get("epoch", 0),
        }
    except Exception as e:
        print(f"Warning: Could not load {checkpoint_path}: {e}")
        return None


def parse_checkpoint_name(name):
    """Parse checkpoint name to extract model and ablation info.
    
    Examples:
        lstm_baseline -> ("lstm_baseline", [])
        lstm_concat_noego -> ("lstm_concat", ["noego"])
        multi_stream_nocontext_noaction -> ("multi_stream", ["nocontext", "noaction"])
    """
    parts = name.split("_")
    
    # Find where ablation suffixes start
    ablations = []
    model_parts = []
    
    for part in parts:
        if part.startswith("no"):
            ablations.append(part)
        else:
            model_parts.append(part)
    
    model = "_".join(model_parts)
    return model, ablations


def collect_all_results(checkpoint_dir="results/checkpoints"):
    """Collect all checkpoint metrics organized by model and ablation."""
    checkpoint_dir = Path(checkpoint_dir)
    results_by_model = defaultdict(dict)
    
    for pt_file in checkpoint_dir.glob("*_best.pt"):
        name = pt_file.stem.replace("_best", "")
        metrics = extract_metrics_from_checkpoint(pt_file)
        
        if metrics:
            model, ablations = parse_checkpoint_name(name)
            ablation_key = tuple(sorted(ablations)) if ablations else ("full",)
            results_by_model[model][ablation_key] = metrics["f1"]
    
    return results_by_model


def plot_model_comparison(results_by_model, output_dir):
    """Plot F1 scores for full models only."""
    if not HAS_MATPLOTLIB:
        return
    
    models = []
    f1_scores = []
    
    for model_name in sorted(results_by_model.keys()):
        if ("full",) in results_by_model[model_name]:
            models.append(model_name)
            f1_scores.append(results_by_model[model_name][("full",)])
    
    if not models:
        print("No full model results found")
        return
    
    plt.figure(figsize=(10, 6))
    colors = sns.color_palette("husl", len(models))
    bars = plt.bar(models, f1_scores, color=colors, alpha=0.8, edgecolor="black", linewidth=1.5)
    
    # Add value labels on bars
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.xlabel("Model", fontsize=12, fontweight='bold')
    plt.ylabel("Validation F1 Score", fontsize=12, fontweight='bold')
    plt.title("Model Comparison: Full Features", fontsize=14, fontweight='bold')
    plt.ylim([0, 1.0])
    plt.xticks(rotation=15, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "01_model_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved model comparison to {output_path}")
    plt.close()


def plot_ablation_heatmap(results_by_model, output_dir):
    """Plot heatmap showing ablation impact per model."""
    if not HAS_MATPLOTLIB:
        return
    
    # Prepare data: rows = models, cols = ablation type, values = F1 delta
    models_to_plot = []
    ablation_types = set()
    
    for model_name, ablations_dict in results_by_model.items():
        if ablations_dict:
            models_to_plot.append(model_name)
            for ablation_key in ablations_dict.keys():
                if ablation_key != ("full",):
                    for ab in ablation_key:
                        ablation_types.add(ab)
    
    if not models_to_plot or not ablation_types:
        print("Not enough ablation data for heatmap")
        return
    
    ablation_types = sorted(list(ablation_types))
    
    # Build matrix
    data = np.zeros((len(models_to_plot), len(ablation_types)))
    
    for i, model_name in enumerate(sorted(models_to_plot)):
        full_f1 = results_by_model[model_name].get(("full",), 0.0)
        
        for j, ablation in enumerate(ablation_types):
            ablation_f1 = results_by_model[model_name].get((ablation,), full_f1)
            delta = ablation_f1 - full_f1  # negative = worse, positive = better
            data[i, j] = delta
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(data, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                xticklabels=ablation_types, yticklabels=sorted(models_to_plot),
                cbar_kws={'label': 'F1 Delta (Full - Ablated)'})
    
    plt.title("Ablation Impact Heatmap (Δ F1 = Full F1 - Ablated F1)", fontsize=14, fontweight='bold')
    plt.xlabel("Ablated Feature", fontsize=12, fontweight='bold')
    plt.ylabel("Model", fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "02_ablation_heatmap.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved ablation heatmap to {output_path}")
    plt.close()


def generate_text_summary(results_by_model, output_dir):
    """Generate a text summary table."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    summary_file = output_dir / "results_summary.txt"
    
    with open(summary_file, "w") as f:
        f.write("="*80 + "\n")
        f.write("PEDESTRIAN CROSSING INTENTION PREDICTION - RESULTS SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        # Full model comparison
        f.write("FULL MODELS (All Features)\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Model':<30} {'Validation F1':<20} {'Status':<20}\n")
        f.write("-"*80 + "\n")
        
        for model_name in sorted(results_by_model.keys()):
            full_f1 = results_by_model[model_name].get(("full",), None)
            if full_f1:
                f.write(f"{model_name:<30} {full_f1:<20.4f} {'✓':<20}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("ABLATION STUDIES\n")
        f.write("="*80 + "\n\n")
        
        for model_name in sorted(results_by_model.keys()):
            f.write(f"\n{model_name.upper()}\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Ablation':<40} {'F1 Score':<20} {'Δ from Full':<20}\n")
            f.write("-"*80 + "\n")
            
            full_f1 = results_by_model[model_name].get(("full",), 0.0)
            f.write(f"{'Full (no ablation)':<40} {full_f1:<20.4f} {'0.0000':<20}\n")
            
            for ablation_key in sorted(results_by_model[model_name].keys()):
                if ablation_key != ("full",):
                    abl_f1 = results_by_model[model_name][ablation_key]
                    delta = abl_f1 - full_f1
                    ablation_name = " + ".join(ablation_key)
                    f.write(f"{ablation_name:<40} {abl_f1:<20.4f} {delta:<20.4f}\n")
    
    print(f"Saved text summary to {summary_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default="results/checkpoints")
    parser.add_argument("--output_dir", default="results/figures")
    args = parser.parse_args()
    
    print("Collecting results...")
    results = collect_all_results(args.checkpoint_dir)
    
    if not results:
        print("No results found. Make sure checkpoints are saved.")
        sys.exit(1)
    
    print(f"Found results for {len(results)} models")
    
    print("Generating visualizations...")
    plot_model_comparison(results, args.output_dir)
    plot_ablation_heatmap(results, args.output_dir)
    generate_text_summary(results, args.output_dir)
    
    print(f"\n✓ All visualizations saved to {args.output_dir}/")
