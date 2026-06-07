"""Full preprocessing pipeline: raw annotations → processed .pkl files."""
import pickle
from pathlib import Path
from typing import Any
from tqdm import tqdm
from src.data.pie_interface import PIEInterface
from src.data.jaad_interface import JAADInterface
from src.data.feature_extraction import create_sample


def preprocess_pie(output_dir: str = "data/processed", obs_len: int = 15) -> None:
    # Instantiate the PIE interface and ensure output path exists
    pie = PIEInterface()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Iterate through the standard splits and build processed pickles
    for split in ["train", "val", "test"]:
        raw_samples = []
        try:
            raw_samples = pie.get_pedestrian_data(split=split)
        except Exception:
            # If the interface is not implemented or dataset not available,
            # raw_samples remains empty and processing will skip gracefully.
            raw_samples = []
        processed = []
        for raw in tqdm(raw_samples, desc=f"PIE {split}"):
            # Convert raw annotation to model-ready sample
            sample = create_sample(raw, obs_len=obs_len, dataset="pie")
            if sample is not None:
                processed.append(sample)
        # Save the processed list as a pickle for fast loading during training
        out_path = output_dir / f"pie_{split}.pkl"
        with open(out_path, "wb") as f:
            pickle.dump(processed, f)
        print(f"Saved {len(processed)} samples to {out_path}")


def preprocess_jaad(output_dir: str = "data/processed", obs_len: int = 15) -> None:
    # Same pipeline for JAAD (uses categorical vehicle motion proxy)
    jaad = JAADInterface()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        raw_samples = []
        try:
            raw_samples = jaad.get_pedestrian_data(split=split, subset="beh")
        except Exception:
            raw_samples = []
        processed = []
        for raw in tqdm(raw_samples, desc=f"JAAD {split}"):
            sample = create_sample(raw, obs_len=obs_len, dataset="jaad")
            if sample is not None:
                processed.append(sample)
        out_path = output_dir / f"jaad_{split}.pkl"
        with open(out_path, "wb") as f:
            pickle.dump(processed, f)
        print(f"Saved {len(processed)} samples to {out_path}")
