from pathlib import Path
import json
import joblib
from typing import Any, Dict

from utils.config import load_yaml
from utils.logger import setup_logger


logger = setup_logger(__name__)

# In-memory cache
_MODEL_CACHE: Dict[str, Any] = {}


def load_local_model() -> Dict[str, Any]:
    """
    Load model, scaler, and metadata from local disk.
    Cached after first load.
    """
    if _MODEL_CACHE:
        logger.info("Using cached model artifacts")
        return _MODEL_CACHE

    logger.info("Loading model artifacts from local disk")

    cfg = load_yaml("configs/inference.yaml")
    local_cfg = cfg["inference"]["local"]

    model_path = Path(local_cfg["model_path"])
    scaler_path = Path(local_cfg["scaler_path"])
    metadata_path = Path(local_cfg["metadata_path"])

    # Validate paths
    for path in [model_path, scaler_path, metadata_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {path}")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    _MODEL_CACHE.update(
        {
            "model": model,
            "scaler": scaler,
            "metadata": metadata,
        }
    )

    logger.info(
        f"Model loaded: {metadata['model_name']} "
        f"(version={metadata['version']})"
    )

    return _MODEL_CACHE


def get_model_bundle() -> Dict[str, Any]:
    """
    Public accessor for inference components.
    """
    return load_local_model()

