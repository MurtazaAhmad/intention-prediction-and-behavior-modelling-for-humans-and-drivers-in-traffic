"""Tests for data pipeline."""
import torch
from src.data.dataset import CrossingDataset
from src.data.feature_extraction import extract_bb_features, extract_ego_features

def test_bb_features_shape():
    bboxes = [[100, 200, 150, 350]] * 15
    features = extract_bb_features(bboxes)
    assert features.shape == (15, 8)
    assert features.dtype.name.startswith("float")

def test_ego_features_shape():
    speeds = [30.0] * 15
    features = extract_ego_features(speeds)
    assert features.shape == (15, 2)

def test_dataset_item_shapes():
    # Integration test: only runs when preprocessed data is present.
    import os
    path = "data/processed/pie_train.pkl"
    if not os.path.exists(path):
        # Skip the test silently when dataset not present in CI or developer machine
        return  # skip
    ds = CrossingDataset(path)
    item = ds[0]
    # Verify tensor shapes match model expectations
    assert item["bb_seq"].shape == (15, 8)
    assert item["ego_speed_seq"].shape == (15, 2)
    assert item["context"].shape == (7,)
    assert item["action_seq"].shape == (15, 3)
    assert item["label"].shape == (1,)
