"""CLI: preprocess datasets.

This script wraps the preprocessing functions and writes processed
pickles to `data/processed/`. It is intentionally minimal — the
dataset-specific wrappers are responsible for parsing annotations.
"""
import argparse
from src.data.preprocessing import preprocess_pie, preprocess_jaad


def main() -> None:
    """CLI entry point for preprocessing pipelines."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["pie", "jaad", "both"], default="both")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--obs_len", type=int, default=15)
    args = parser.parse_args()
    if args.dataset in ("pie", "both"):
        preprocess_pie(args.output, args.obs_len)
    if args.dataset in ("jaad", "both"):
        preprocess_jaad(args.output, args.obs_len)


if __name__ == "__main__":
    main()
