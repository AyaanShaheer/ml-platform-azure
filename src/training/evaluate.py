from sklearn.metrics import accuracy_score, f1_score
from utils.logger import setup_logger

logger = setup_logger(__name__)


def evaluate_model(y_true, y_pred) -> dict:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }

    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"F1 (weighted): {metrics['f1_weighted']:.4f}")

    return metrics

