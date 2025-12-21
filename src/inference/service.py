from typing import List
import time
import pandas as pd

from inference.model_loader import get_model_bundle
from inference.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)
from inference.metrics import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    ERROR_COUNT,
    MODEL_PREDICTIONS,
)
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Mapping from API schema → training feature names
FEATURE_RENAME_MAP = {
    "fixed_acidity": "fixed acidity",
    "volatile_acidity": "volatile acidity",
    "citric_acid": "citric acid",
    "residual_sugar": "residual sugar",
    "chlorides": "chlorides",
    "free_sulfur_dioxide": "free sulfur dioxide",
    "total_sulfur_dioxide": "total sulfur dioxide",
    "density": "density",
    "pH": "pH",
    "sulphates": "sulphates",
    "alcohol": "alcohol",
}


def _records_to_dataframe(records: List[PredictionRequest]) -> pd.DataFrame:
    """
    Convert PredictionRequest records to training-compatible DataFrame,
    including feature renaming and feature engineering.
    """
    df = pd.DataFrame([r.dict() for r in records])

    # Rename to training feature names
    df = df.rename(columns=FEATURE_RENAME_MAP)

    # --- Feature engineering (MUST match training exactly) ---
    df["total_acidity"] = (
        df["fixed acidity"]
        + df["volatile acidity"]
        + df["citric acid"]
    )

    df["sulfur_dioxide_ratio"] = (
        df["free sulfur dioxide"] / df["total sulfur dioxide"]
    )

    df["acidity_to_ph_ratio"] = df["total_acidity"] / df["pH"]

    return df


def predict_single(record: PredictionRequest) -> PredictionResponse:
    start_time = time.time()

    try:
        bundle = get_model_bundle()
        model = bundle["model"]
        scaler = bundle["scaler"]
        metadata = bundle["metadata"]

        df = _records_to_dataframe([record])

        # Ensure correct feature order
        feature_order = metadata["features"]
        df = df[feature_order]

        df_scaled = scaler.transform(df)
        prediction = int(model.predict(df_scaled)[0])

        duration = time.time() - start_time

        # ---- METRICS ----
        REQUEST_COUNT.labels(
            method="POST",
            endpoint="/predict",
            status="200",
        ).inc()

        REQUEST_LATENCY.labels(
            endpoint="/predict"
        ).observe(duration)

        MODEL_PREDICTIONS.labels(
            model_name=metadata["model_name"],
            model_version=metadata["version"],
        ).inc()

        logger.info(f"Prediction generated: {prediction}")

        return PredictionResponse(
            prediction=prediction,
            model_name=metadata["model_name"],
            model_version=metadata["version"],
        )

    except Exception as e:
        ERROR_COUNT.labels(endpoint="/predict").inc()
        logger.exception("Prediction failed")
        raise e


def predict_batch(batch: BatchPredictionRequest) -> BatchPredictionResponse:
    start_time = time.time()

    try:
        bundle = get_model_bundle()
        model = bundle["model"]
        scaler = bundle["scaler"]
        metadata = bundle["metadata"]

        df = _records_to_dataframe(batch.records)

        feature_order = metadata["features"]
        df = df[feature_order]

        df_scaled = scaler.transform(df)
        preds = model.predict(df_scaled)

        duration = time.time() - start_time

        # ---- METRICS ----
        REQUEST_COUNT.labels(
            method="POST",
            endpoint="/predict/batch",
            status="200",
        ).inc()

        REQUEST_LATENCY.labels(
            endpoint="/predict/batch"
        ).observe(duration)

        MODEL_PREDICTIONS.labels(
            model_name=metadata["model_name"],
            model_version=metadata["version"],
        ).inc(len(preds))

        responses = [
            PredictionResponse(
                prediction=int(p),
                model_name=metadata["model_name"],
                model_version=metadata["version"],
            )
            for p in preds
        ]

        logger.info(f"Batch prediction completed for {len(responses)} records")

        return BatchPredictionResponse(predictions=responses)

    except Exception as e:
        ERROR_COUNT.labels(endpoint="/predict/batch").inc()
        logger.exception("Batch prediction failed")
        raise e

