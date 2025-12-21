import pandas as pd
from utils.logger import setup_logger

logger = setup_logger(__name__)


def apply_feature_engineering(df: pd.DataFrame, feature_config: dict) -> pd.DataFrame:
    """
    Apply derived feature transformations defined in config.
    """
    df = df.copy()

    for feature in feature_config.get("derived_features", []):
        name = feature["name"]
        expression = feature["expression"]

        logger.info(f"Creating feature: {name}")
        df[name] = df.eval(expression)

    return df

