#!/bin/bash
# Quick script to generate all results once ablations complete

set -e

cd "$(dirname "$0")"

echo "=========================================="
echo "RESULTS AGGREGATION & VISUALIZATION"
echo "=========================================="
echo ""

# Check that ablations completed
echo "[1/3] Checking for ablation checkpoints..."
if [ ! -f "results/checkpoints/multi_stream_noaction_best.pt" ]; then
    echo "WARNING: Some ablation checkpoints not found yet"
    echo "Please wait for all ablations to complete"
    exit 1
fi

echo "✓ Ablation checkpoints found"
echo ""

# Run aggregation
echo "[2/3] Aggregating results..."
PYTHONPATH=. python3 scripts/aggregate_results.py

echo ""
echo "[3/3] Generating visualizations..."
PYTHONPATH=. python3 scripts/visualise_results.py --output_dir results/figures

echo ""
echo "=========================================="
echo "✓ RESULTS COMPLETE!"
echo "=========================================="
echo ""
echo "Generated files:"
echo "  - results/all_results.csv"
echo "  - results/figures/01_model_comparison.png"
echo "  - results/figures/02_ablation_heatmap.png"
echo "  - results/figures/results_summary.txt"
echo ""
echo "Next: Run tests/ and write thesis chapters"
echo ""
