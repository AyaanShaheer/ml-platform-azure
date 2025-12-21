from prometheus_client import Counter, Histogram, Gauge

# Total HTTP requests
REQUEST_COUNT = Counter(
    "inference_requests_total",
    "Total number of inference HTTP requests",
    ["method", "endpoint", "status"],
)

# Request latency
REQUEST_LATENCY = Histogram(
    "inference_request_latency_seconds",
    "Inference request latency in seconds",
    ["endpoint"],
)

# Error count
ERROR_COUNT = Counter(
    "inference_errors_total",
    "Total number of inference errors",
    ["endpoint"],
)

# Total model predictions
MODEL_PREDICTIONS = Counter(
    "model_predictions_total",
    "Total number of predictions made",
    ["model_name", "model_version"],
)

# Model info (static)
MODEL_INFO = Gauge(
    "model_info",
    "Model metadata information",
    ["model_name", "model_version"],
)

