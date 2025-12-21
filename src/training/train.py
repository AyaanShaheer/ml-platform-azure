import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from utils.config import load_yaml
from utils.reproducibility import set_seed
from utils.logger import setup_logger
from training.model import WineQualityModel
from training.evaluate import evaluate_model


logger = setup_logger(__name__, log_file="logs/training.log")

# MLflow client configuration
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("wine_quality_phase1")


def train() -> None:
    # Reproducibility
    set_seed(42)

    # Load configs
    data_cfg = load_yaml("configs/data.yaml")
    train_cfg = load_yaml("configs/training.yaml")

    train_path = data_cfg["paths"]["train"]
    test_path = data_cfg["paths"]["test"]
    target = data_cfg["validation"]["target_column"]

    # Load data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Start MLflow run
    with mlflow.start_run(run_name="wine-quality-rf"):

        # Log hyperparameters
        for key, value in train_cfg["hyperparameters"].items():
            mlflow.log_param(key, value)

        logger.info("Training RandomForest model")
        model = WineQualityModel(train_cfg["hyperparameters"])
        model.train(X_train, y_train)

        # Evaluation
        y_pred = model.predict(X_test)
        metrics = evaluate_model(y_test, y_pred)

        # Log metrics
        for key, value in metrics.items():
            mlflow.log_metric(key, value)

        # Save model
        Path("models").mkdir(exist_ok=True)
        model_path = "models/wine_quality_rf_v1.joblib"
        model.save(model_path)

        # Save metadata
        metadata = {
            "model_type": train_cfg["model"]["type"],
            "model_name": train_cfg["model"]["name"],
            "version": train_cfg["model"]["version"],
            "trained_at": datetime.utcnow().isoformat(),
            "metrics": metrics,
            "features": list(X_train.columns),
            "hyperparameters": train_cfg["hyperparameters"],
            "model_path": model_path,
        }

        metadata_path = "models/metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        # Log artifacts to MLflow (Azure Blob)
        mlflow.log_artifact(model_path)
        mlflow.log_artifact(metadata_path)
        mlflow.log_artifact("models/scaler.joblib")

        logger.info("Training completed successfully")


if __name__ == "__main__":
    train()

