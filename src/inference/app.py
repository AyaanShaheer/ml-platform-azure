from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response

from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from inference.metrics import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    ERROR_COUNT,
    MODEL_INFO,
)


from inference.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)

from inference.service import predict_single, predict_batch
from inference.model_loader import get_model_bundle
from utils.config import load_yaml
from utils.logger import setup_logger

logger = setup_logger(__name__)

# ---------------------------------------------------------------------
# Load config
# ---------------------------------------------------------------------
cfg = load_yaml("configs/inference.yaml")
api_cfg = cfg["inference"]["api"]
runtime_cfg = cfg["inference"]["runtime"]

# ---------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------
app = FastAPI(
    title="Wine Quality Inference API",
    version="1.0.0",
    root_path=api_cfg["root_path"],
)

# ---------------------------------------------------------------------
# Startup: eager model loading (optional)
# ---------------------------------------------------------------------
@app.on_event("startup")
def startup_event():
    logger.info("Inference service starting up")

    if runtime_cfg.get("eager_load", False):
        try:
            get_model_bundle()
            logger.info("Model loaded successfully at startup")
        except Exception as e:
            logger.exception("Model loading failed at startup")
            raise RuntimeError("Model loading failed") from e
    
    bundle = get_model_bundle()
    meta = bundle["metadata"]

    MODEL_INFO.labels(
        model_name=meta["model_name"],
         model_version=meta["version"],
).set(1)



# ---------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------
@app.get("/health")
def health_check():
    try:
        bundle = get_model_bundle()
        metadata = bundle["metadata"]

        return {
            "status": "ok",
            "model_name": metadata["model_name"],
            "model_version": metadata["version"],
        }

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable"},
        )


# ---------------------------------------------------------------------
# Metrics endpoint (Prometheus)
# ---------------------------------------------------------------------
@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# ---------------------------------------------------------------------
# Prediction endpoints
# ---------------------------------------------------------------------
@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    endpoint = "/predict"

    with REQUEST_LATENCY.labels(endpoint=endpoint).time():
        try:
            response = predict_single(request)
            REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
            return response

        except Exception as e:
            ERROR_COUNT.labels(endpoint=endpoint).inc()
            REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
            logger.exception("Prediction failed")
            raise HTTPException(status_code=500, detail="Prediction failed")



@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch_endpoint(request: BatchPredictionRequest):
    endpoint = "/predict/batch"

    with REQUEST_LATENCY.labels(endpoint=endpoint).time():
        try:
            response = predict_batch(request)
            REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
            return response

        except Exception as e:
            ERROR_COUNT.labels(endpoint=endpoint).inc()
            REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
            logger.exception("Batch prediction failed")
            raise HTTPException(status_code=500, detail="Batch prediction failed")


