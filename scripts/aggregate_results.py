"""
Final results aggregation: Combine validation and test metrics into comparison tables.

Generates:
1. Model comparison table (full models only)
2. Ablation analysis table (showing feature importance)
3. CSV export for analysis

Usage:
    python scripts/aggregate_results.py
"""

import json
import torch
import pandas as pd
from pathlib import Path
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def extract_metrics_from_checkpoint(checkpoint_path):
    """Extract metrics from checkpoint file."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        return {
            "val_f1": float(checkpoint.get("val_metric", 0.0)),
            "epoch": int(checkpoint.get("epoch", 0)),
        }
    except Exception as e:
        print(f"Warning: Could not load {checkpoint_path}: {e}")
        return None


def parse_checkpoint_name(name):
    """Parse checkpoint name.
    
    Examples:
        lstm_baseline -> ("lstm_baseline", None)
        lstm_concat_noego -> ("lstm_concat", "noego")
        multi_stream_nocontext -> ("multi_stream", "nocontext")
    """
    if "_nogo" in name or "_noaction" in name or "_nocontext" in name:
        # Has ablation suffix
        parts = name.rsplit("_", 1)
        if len(parts) == 2:
            return parts[0], parts[1]
    return name, None


def collect_all_results(checkpoint_dir="results/checkpoints"):
    """Collect all checkpoint metrics."""
    checkpoint_dir = Path(checkpoint_dir)
    results = defaultdict(lambda: defaultdict(dict))
    
    for pt_file in checkpoint_dir.glob("*_best.pt"):
        checkpoint_name = pt_file.stem.replace("_best", "")
        metrics = extract_metrics_from_checkpoint(pt_file)
        
        if metrics:
            model_name, ablation = parse_checkpoint_name(checkpoint_name)
            key = ablation if ablation else "full"
            results[model_name][key] = metrics
    
    return results


def generate_model_comparison_table(results):
    """Generate comparison table for full models."""
    print("\n" + "="*80)
    print("MODEL COMPARISON (Full Features)")
    print("="*80)
    
    table_data = []
    
    for model_name in sorted(results.keys()):
        if "full" in results[model_name]:
            metrics = results[model_name]["full"]
            table_data.append({
                "Model": model_name,
                "Validation F1": metrics["val_f1"],
                "Best Epoch": metrics["epoch"],
            })
    
    df = pd.DataFrame(table_data).sort_values("Validation F1", ascending=False)
    
    print(df.to_string(index=False))
    print("="*80 + "\n")
    
    return df


def generate_ablation_analysis_table(results):
    """Generate ablation analysis showing feature importance."""
    print("\n" + "="*80)
    print("ABLATION ANALYSIS (Feature Importance)")
    print("="*80)
    
    ablation_data = []
    
    for model_name in sorted(results.keys()):
        if "full" not in results[model_name]:
            continue
        
        full_f1 = results[model_name]["full"]["val_f1"]
        
        for ablation_type in ["noego", "noaction", "nocontext"]:
            if ablation_type in results[model_name]:
                abl_f1 = results[model_name][ablation_type]["val_f1"]
                f1_delta = abl_f1 - full_f1  # negative = feature is important
                f1_drop_pct = ((full_f1 - abl_f1) / full_f1 * 100) if full_f1 > 0 else 0
                
                ablation_data.append({
                    "Model": model_name,
                    "Ablated Feature": ablation_type.replace("no", ""),
                    "Full F1": full_f1,
                    "Ablated F1": abl_f1,
                    "F1 Delta": f1_delta,
                    "% Drop": f1_drop_pct,
                })
    
    if ablation_data:
        df = pd.DataFrame(ablation_data)
        
        # Sort by feature importance
        df["Importance"] = -df["F1 Delta"]  # More negative delta = more important
        
        for feature in ["ego", "action", "context"]:
            feature_df = df[df["Ablated Feature"] == feature].sort_values("Importance", ascending=False)
            if len(feature_df) > 0:
                print(f"\n{feature.upper()} Stream Importance:")
                print("-"*80)
                print(feature_df[["Model", "Full F1", "Ablated F1", "F1 Delta", "% Drop"]].to_string(index=False))
    
    print("\n" + "="*80 + "\n")
    
    return df if ablation_data else None


def save_results_to_csv(results, output_dir="results"):
    """Save results to CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Flatten results for CSV
    rows = []
    for model_name in sorted(results.keys()):
        for ablation_type in sorted(results[model_name].keys()):
            metrics = results[model_name][ablation_type]
            rows.append({
                "model": model_name,
                "ablation": ablation_type,
                "val_f1": metrics["val_f1"],
                "best_epoch": metrics["epoch"],
            })
    
    df = pd.DataFrame(rows)
    csv_path = output_dir / "all_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}")
    
    return df


def print_key_findings(results):
    """Print key findings from results."""
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    
    # Best full model
    best_model = None
    best_f1 = 0
    for model_name in results.keys():
        if "full" in results[model_name]:
            f1 = results[model_name]["full"]["val_f1"]
            if f1 > best_f1:
                best_f1 = f1
                best_model = model_name
    
    if best_model:
        print(f"\n✓ Best Model: {best_model} (F1 = {best_f1:.4f})")
    
    # Feature importance ranking
    print("\n✓ Feature Importance (by average F1 drop when ablated):")
    feature_drops = defaultdict(list)
    
    for model_name in results.keys():
        if "full" not in results[model_name]:
            continue
        full_f1 = results[model_name]["full"]["val_f1"]
        
        for ablation_type in ["noego", "noaction", "nocontext"]:
            if ablation_type in results[model_name]:
                abl_f1 = results[model_name][ablation_type]["val_f1"]
                drop = full_f1 - abl_f1
                feature = ablation_type.replace("no", "")
                feature_drops[feature].append(drop)
    
    if feature_drops:
        avg_drops = {f: sum(drops)/len(drops) for f, drops in feature_drops.items()}
        for feature, avg_drop in sorted(avg_drops.items(), key=lambda x: -x[1]):
            print(f"  - {feature:10s}: avg F1 drop = {avg_drop:.4f}")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    print("Collecting results from checkpoints...")
    results = collect_all_results()
    
    if not results:
        print("No results found!")
        sys.exit(1)
    
    print(f"Found {sum(len(v) for v in results.values())} checkpoint(s) across {len(results)} model(s)")
    
    # Generate tables
    df_comparison = generate_model_comparison_table(results)
    df_ablation = generate_ablation_analysis_table(results)
    
    # Save to CSV
    save_results_to_csv(results)
    
    # Print key findings
    print_key_findings(results)
