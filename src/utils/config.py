"""YAML config loader with defaults merging."""
import yaml
from pathlib import Path
from typing import Any

def load_config(config_path: str, base_path: str = "configs/base.yaml") -> dict[str, Any]:
    """Load a config file and merge with base defaults."""
    base = {}
    if Path(base_path).exists():
        with open(base_path) as f:
            base = yaml.safe_load(f) or {}
    with open(config_path) as f:
        override = yaml.safe_load(f) or {}
    merged = {**base, **override}
    return merged
