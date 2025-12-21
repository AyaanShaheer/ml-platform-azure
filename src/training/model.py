from sklearn.ensemble import RandomForestClassifier
import joblib
from pathlib import Path

from utils.logger import setup_logger

logger = setup_logger(__name__)


class WineQualityModel:
    def __init__(self, params: dict):
        self.params = params
        self.model = RandomForestClassifier(**params)

    def train(self, X, y) -> None:
        logger.info("Training RandomForest model")
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")

    def feature_importance(self, feature_names: list) -> dict:
        return dict(zip(feature_names, self.model.feature_importances_))


