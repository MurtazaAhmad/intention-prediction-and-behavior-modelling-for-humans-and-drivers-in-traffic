"""Visualization utilities for results."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def plot_model_comparison(results_json_path: str, output_dir: str = "results/figures") -> None:
    """
    Plot bar charts comparing all models.

    Expects results_json_path from evaluate.py (list of dicts with metrics).
    """
    import json

    with open(results_json_path) as f:
        results = json.load(f)

    # Filter full model results (no ablation)
    full_results = [r for r in results if "_no" not in r["model"]]

    df = pd.DataFrame(
        [
            {
                "model": r["model"],
                "accuracy": r["metrics"]["accuracy"],
                "f1": r["metrics"]["f1"],
                "auc": r["metrics"]["auc"],
                "recall": r["metrics"]["recall"],
            }
            for r in full_results
        ]
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    metrics = ["accuracy", "f1", "auc", "recall"]

    for ax, metric in zip(axes.flat, metrics):
        df.plot(x="model", y=metric, kind="bar", ax=ax, legend=False)
        ax.set_title(f"{metric.upper()}")
        ax.set_ylabel(metric)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(f"{output_dir}/model_comparison.png", dpi=100, bbox_inches="tight")
    plt.close()


def plot_ablation_heatmap(ablation_csv_path: str, metric: str = "f1",
                          output_dir: str = "results/figures") -> None:
    """
    Plot heatmap of ablation results.

    Shows how each ablation affects a given metric.
    """
    df = pd.read_csv(ablation_csv_path, index_col=0)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        df[[metric]].T,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        center=df[metric].max() * 0.9,
        cbar_kws={"label": metric},
        ax=ax,
    )
    ax.set_title(f"Ablation Study: {metric}")
    ax.set_xlabel("Ablation Condition")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model_name = Path(ablation_csv_path).stem.replace("ablation_", "").split("_")[0]
    plt.savefig(f"{output_dir}/ablation_{model_name}.png", dpi=100, bbox_inches="tight")
    plt.close()


def plot_tte_curves(tte_csv_paths: dict[str, str], metric: str = "f1",
                    output_dir: str = "results/figures") -> None:
    """
    Plot performance vs TTE for multiple models.

    Args:
        tte_csv_paths: {model_name: csv_path}
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    for model_name, csv_path in tte_csv_paths.items():
        df = pd.read_csv(csv_path, index_col=0)
        ttes = [idx.replace("TTE_", "") for idx in df.index]
        ax.plot(ttes, df[metric], marker="o", label=model_name)

    ax.set_xlabel("Time-To-Event (frames)")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"Performance vs Prediction Horizon ({metric})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(f"{output_dir}/tte_curves.png", dpi=100, bbox_inches="tight")
    plt.close()


def plot_cross_dataset_comparison(cross_dataset_csv_paths: dict[str, str],
                                  output_dir: str = "results/figures") -> None:
    """
    Plot cross-dataset generalization gap.

    Args:
        cross_dataset_csv_paths: {model_name: csv_path}
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    models = []
    pie_f1s = []
    jaad_f1s = []

    for model_name, csv_path in cross_dataset_csv_paths.items():
        df = pd.read_csv(csv_path, index_col=0)
        models.append(model_name)
        # Access by row name and column name
        pie_f1s.append(float(df.loc["f1", "pie_test"]))
        jaad_f1s.append(float(df.loc["f1", "jaad_test"]))

    # Plot 1: Side-by-side comparison
    x = np.arange(len(models))
    width = 0.35
    ax1.bar(x - width / 2, pie_f1s, width, label="PIE (train)", alpha=0.8)
    ax1.bar(x + width / 2, jaad_f1s, width, label="JAAD (test)", alpha=0.8)
    ax1.set_xlabel("Model")
    ax1.set_ylabel("F1 Score")
    ax1.set_title("Cross-Dataset Performance")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha="right")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Generalization gap
    gaps = [p - j for p, j in zip(pie_f1s, jaad_f1s)]
    ax2.bar(models, gaps, alpha=0.8, color="coral")
    ax2.set_xlabel("Model")
    ax2.set_ylabel("Generalization Gap (PIE F1 - JAAD F1)")
    ax2.set_title("Generalization Gap")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(f"{output_dir}/cross_dataset.png", dpi=100, bbox_inches="tight")
    plt.close()


def create_summary_table(results_json_path: str, output_dir: str = "results/tables") -> pd.DataFrame:
    """
    Create a summary table of all model results.

    Extracts full model results from evaluate.py output.
    """
    import json

    with open(results_json_path) as f:
        results = json.load(f)

    # Filter full model results
    full_results = [r for r in results if "_no" not in r["model"]]

    rows = []
    for r in full_results:
        rows.append(
            {
                "Model": r["model"],
                "Accuracy": f"{r['metrics']['accuracy']:.4f}",
                "Precision": f"{r['metrics']['precision']:.4f}",
                "Recall": f"{r['metrics']['recall']:.4f}",
                "F1": f"{r['metrics']['f1']:.4f}",
                "AUC": f"{r['metrics']['auc']:.4f}",
            }
        )

    df = pd.DataFrame(rows)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{output_dir}/model_comparison.csv", index=False)

    return df
