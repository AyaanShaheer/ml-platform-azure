import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from utils.config import load_yaml
from utils.logger import setup_logger
from data.features import apply_feature_engineering

logger = setup_logger(__name__)


def preprocess() -> None:
    data_cfg = load_yaml("configs/data.yaml")
    feature_cfg = load_yaml("configs/features.yaml")

    raw_path = data_cfg["paths"]["raw"]
    sep = data_cfg["dataset"]["separator"]
    target = data_cfg["validation"]["target_column"]

    df = pd.read_csv(raw_path, sep=sep)

    # Feature engineering FIRST
    df = apply_feature_engineering(df, feature_cfg)

    # Split
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=data_cfg["split"]["test_size"],
        random_state=data_cfg["split"]["random_state"],
        stratify=y if data_cfg["split"]["stratify"] else None,
    )

    logger.info(f"Train shape: {X_train.shape}")
    logger.info(f"Test shape: {X_test.shape}")

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler
    Path("models").mkdir(exist_ok=True)
    joblib.dump(scaler, "models/scaler.joblib")

    # Save processed data
    processed_dir = Path(data_cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.concat(
        [pd.DataFrame(X_train_scaled, columns=X_train.columns), y_train.reset_index(drop=True)],
        axis=1,
    )
    test_df = pd.concat(
        [pd.DataFrame(X_test_scaled, columns=X_test.columns), y_test.reset_index(drop=True)],
        axis=1,
    )

    train_df.to_csv(data_cfg["paths"]["train"], index=False)
    test_df.to_csv(data_cfg["paths"]["test"], index=False)

    logger.info("Preprocessing completed successfully")


if __name__ == "__main__":
    preprocess()

