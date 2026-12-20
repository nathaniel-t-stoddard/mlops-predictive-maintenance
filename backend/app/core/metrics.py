from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter("pdm_http_requests_total", "HTTP requests", ["method", "route", "status"])
PREDICTIONS = Counter("pdm_predictions_total", "Predictions made", ["alias", "kind", "path"])
PREDICT_SECONDS = Histogram(
    "pdm_predict_seconds",
    "Model scoring time per call",
    ["alias", "path"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
CYCLES_INGESTED = Counter("pdm_cycles_ingested_total", "Sensor cycles ingested")
DRIFT_STATUS = Gauge("pdm_drift_max_psi", "Largest per-sensor PSI in the latest drift report")
ENVELOPE = Gauge("pdm_outside_envelope_share", "Share of recent cycles outside the training operating envelope")
MODEL_INFO = Gauge("pdm_model_version", "Loaded model version per alias", ["alias", "kind"])
LOW_RUL = Gauge("pdm_engines_below_threshold", "In-service engines with predicted RUL below the planning threshold")
