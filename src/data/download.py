import urllib.request
from pathlib import Path

from utils.config import load_yaml
from utils.logger import setup_logger

logger = setup_logger(__name__)


def download_dataset() -> None:
    """
    Download the raw dataset if it does not already exist.
    """
    config = load_yaml("configs/data.yaml")

    url = config["dataset"]["url"]
    sep = config["dataset"]["separator"]
    raw_path = Path(config["paths"]["raw"])

    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_path.exists():
        logger.info(f"Raw dataset already exists at {raw_path}")
        return

    logger.info(f"Downloading dataset from {url}")
    urllib.request.urlretrieve(url, raw_path)

    logger.info(f"Dataset downloaded to {raw_path}")
    logger.info(f"CSV separator is '{sep}'")


if __name__ == "__main__":
    download_dataset()

