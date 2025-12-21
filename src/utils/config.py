from pathlib import Path
from typing import Any, Dict
import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.

    Args:
        path: Path to YAML file

    Returns:
        Parsed configuration dictionary
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_all_configs() -> Dict[str, Dict[str, Any]]:
    """
    Load all Phase 1 configuration files.

    Returns:
        Dictionary with keys: data, features, training
    """
    return {
        "data": load_yaml("configs/data.yaml"),
        "features": load_yaml("configs/features.yaml"),
        "training": load_yaml("configs/training.yaml"),
    }

