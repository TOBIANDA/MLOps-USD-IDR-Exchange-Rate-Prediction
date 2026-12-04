"""
Prometheus-instrumented MLflow PyFunc Scoring Server wrapper for LK-11.

Wraps the native MLflow PyFunc ASGI application (`mlflow.pyfunc.scoring_server.init`)
without altering `/ping`, `/health`, `/version`, or `/invocations` behavior, while
exposing operational (latency, RPS, CPU, RAM) and model/drift/decay metrics on `/metrics`.
"""

from collections import deque
import json
import math
import os
from pathlib import Path
import socket
import statistics
import time
from typing import Any, Deque, Optional, Sequence

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

DEFAULT_MODEL_PATH = os.getenv("MODEL_PATH", "/opt/ml/model")
DEFAULT_METADATA_PATH = os.getenv("MODEL_METADATA_PATH", "/opt/mlflow/models/best_model_metadata.json")


def _load_baseline_config() -> dict:
    """Load drift & evaluation baselines dynamically from metadata JSON / env vars with BI 440d fallback."""
    cfg = {
        "ref_train_mean_idr": float(os.getenv("REF_TRAIN_MEAN_IDR", "16943.60")),
        "ref_train_std_idr": float(os.getenv("REF_TRAIN_STD_IDR", "617.40")),
        "validated_test_mae_idr": float(os.getenv("VALIDATED_TEST_MAE_IDR", "32.65")),
        "validated_test_rmse_idr": float(os.getenv("VALIDATED_TEST_RMSE_IDR", "40.22")),
        "validated_test_mape_pct": float(os.getenv("VALIDATED_TEST_MAPE_PCT", "0.180")),
        "validated_dir_acc_pct": float(os.getenv("VALIDATED_DIR_ACC_PCT", "66.7")),
        "naive_rw_mae_idr": float(os.getenv("NAIVE_RW_MAE_IDR", "34.94")),
        "lk01_mae_threshold_idr": float(os.getenv("LK01_MAE_THRESHOLD_IDR", "75.0")),
        "lk01_latency_sla_seconds": float(os.getenv("LK01_LATENCY_SLA_SECONDS", "0.100")),
    }
    meta_file = Path(DEFAULT_METADATA_PATH)
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            metrics = meta.get("metrics", {})
            if "MAE" in metrics:
                cfg["validated_test_mae_idr"] = float(metrics["MAE"])
            if "RMSE" in metrics:
                cfg["validated_test_rmse_idr"] = float(metrics["RMSE"])
            if "MAPE_pct" in metrics:
                cfg["validated_test_mape_pct"] = float(metrics["MAPE_pct"])
            if "Directional_Accuracy_pct" in metrics:
                cfg["validated_dir_acc_pct"] = float(metrics["Directional_Accuracy_pct"])
        except Exception:
            pass
    return cfg


_BASELINE_CFG = _load_baseline_config()

# Genuine Bank Indonesia 440-day training split baseline & LK-01 thresholds
REF_TRAIN_MEAN_IDR = _BASELINE_CFG["ref_train_mean_idr"]
REF_TRAIN_STD_IDR = _BASELINE_CFG["ref_train_std_idr"]
VALIDATED_TEST_MAE_IDR = _BASELINE_CFG["validated_test_mae_idr"]
VALIDATED_TEST_RMSE_IDR = _BASELINE_CFG["validated_test_rmse_idr"]
VALIDATED_TEST_MAPE_PCT = _BASELINE_CFG["validated_test_mape_pct"]
VALIDATED_DIR_ACC_PCT = _BASELINE_CFG["validated_dir_acc_pct"]
NAIVE_RW_MAE_IDR = _BASELINE_CFG["naive_rw_mae_idr"]
LK01_MAE_THRESHOLD_IDR = _BASELINE_CFG["lk01_mae_threshold_idr"]
LK01_LATENCY_SLA_SECONDS = _BASELINE_CFG["lk01_latency_sla_seconds"]

# Genuine Bank Indonesia 440-day training decile edges & proportions for PSI (Bab 11 Slide 13)
REF_TRAIN_PSI_EDGES = (
    16327.64,
    16396.18,
    16498.58,
    16665.91,
    16781.49,
    16886.62,
    17051.13,
    17763.78,
    17998.54,
)
REF_TRAIN_PSI_PROPS = (0.1, 0.1, 0.1, 0.1, 0.0977, 0.1023, 0.1, 0.1, 0.0977, 0.1023)


def compute_psi(
    observed: Sequence[float],
    edges: Sequence[float] = REF_TRAIN_PSI_EDGES,
    ref_props: Sequence[float] = REF_TRAIN_PSI_PROPS,
) -> float:
    """Compute Population Stability Index (PSI) of observed values vs 440-day BI baseline."""
    n = len(observed)
    if n == 0:
        return 0.0
    n_bins = len(edges) + 1
    counts = [0] * n_bins
    for val in observed:
        placed = False
        for idx, edge in enumerate(edges):
            if val < edge:
                counts[idx] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    eps = 1e-4
    psi = 0.0
    for c, ref_p in zip(counts, ref_props):
        obs_p = max(c / n, eps)
        exp_p = max(float(ref_p), eps)
        psi += (obs_p - exp_p) * math.log(obs_p / exp_p)
    return round(float(psi), 4)

REQUESTS_TOTAL = Counter(
    "mlflow_model_requests_total",
    "Total HTTP requests served by MLflow model container",
    ["method", "endpoint", "status", "replica"],
)
INFERENCE_LATENCY_SECONDS = Histogram(
    "mlflow_model_inference_latency_seconds",
    "Inference latency distribution in seconds for POST /invocations",
    ["replica"],
    buckets=[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
CPU_PERCENT_GAUGE = Gauge(
    "mlflow_model_cpu_percent",
    "Process CPU utilization percentage for MLflow model replica",
    ["replica"],
)
MEMORY_RSS_BYTES_GAUGE = Gauge(
    "mlflow_model_memory_rss_bytes",
    "Resident set size memory usage in bytes for MLflow model replica",
    ["replica"],
)
MEMORY_PERCENT_GAUGE = Gauge(
    "mlflow_model_memory_percent",
    "Process memory utilization percentage",
    ["replica"],
)
UPTIME_SECONDS_GAUGE = Gauge(
    "mlflow_model_uptime_seconds",
    "Container process uptime in seconds",
    ["replica"],
)

PREDICTION_IDR_GAUGE = Gauge(
    "mlflow_model_prediction_idr",
    "Latest USD/IDR exchange rate prediction in IDR",
    ["replica"],
)
PREDICTION_DISTRIBUTION_HIST = Histogram(
    "mlflow_model_prediction_distribution_idr",
    "Histogram of predicted USD/IDR exchange rate values",
    ["replica"],
    buckets=[16000.0, 16500.0, 17000.0, 17500.0, 18000.0, 18250.0, 18500.0, 19000.0],
)
INPUT_JUAL_LAG1_GAUGE = Gauge(
    "mlflow_model_input_jual_lag1_idr",
    "Latest observed jual_lag_1 input feature value in IDR",
    ["replica"],
)
PREDICTION_DELTA_GAUGE = Gauge(
    "mlflow_model_prediction_delta_idr",
    "Predicted daily delta (prediction - jual_lag_1) in IDR",
    ["replica"],
)
INPUT_DRIFT_ZSCORE_GAUGE = Gauge(
    "mlflow_model_input_drift_zscore",
    "Absolute covariate shift z-score of jual_lag_1 vs 440-day BI training mean/std",
    ["replica"],
)
INPUT_DRIFT_PSI_GAUGE = Gauge(
    "mlflow_model_input_drift_psi",
    "Population Stability Index (PSI) of rolling jual_lag_1 window vs 440-day BI baseline (>0.2 significant drift)",
    ["replica"],
)
INPUT_ROLLING_MEAN_GAUGE = Gauge(
    "mlflow_model_input_rolling_mean_idr",
    "Rolling mean of incoming jual_lag_1 input feature in IDR (last 60 requests)",
    ["replica"],
)
INPUT_ROLLING_MEDIAN_GAUGE = Gauge(
    "mlflow_model_input_rolling_median_idr",
    "Rolling median of incoming jual_lag_1 input feature in IDR (last 60 requests)",
    ["replica"],
)
INPUT_ROLLING_STD_GAUGE = Gauge(
    "mlflow_model_input_rolling_std_idr",
    "Rolling standard deviation of incoming jual_lag_1 input feature in IDR (last 60 requests)",
    ["replica"],
)
PREDICTION_DRIFT_PCT_GAUGE = Gauge(
    "mlflow_model_prediction_drift_pct",
    "Absolute percentage shift of latest prediction vs 440-day BI training mean",
    ["replica"],
)
ROLLING_MAE_GAUGE = Gauge(
    "mlflow_model_rolling_mae_idr",
    "Online 14-day rolling MAE in IDR compared against Naive & LK-01 thresholds",
    ["replica"],
)
ABS_ERROR_GAUGE = Gauge(
    "mlflow_model_latest_abs_error_idr",
    "Latest absolute prediction error |actual - pred| when ground truth is supplied",
    ["replica"],
)

EVAL_MAE_GAUGE = Gauge(
    "mlflow_model_eval_mae_idr",
    "Validated out-of-sample MAE in IDR for Production model",
    ["model_version"],
)
EVAL_RMSE_GAUGE = Gauge(
    "mlflow_model_eval_rmse_idr",
    "Validated out-of-sample RMSE in IDR for Production model",
    ["model_version"],
)
EVAL_MAPE_GAUGE = Gauge(
    "mlflow_model_eval_mape_pct",
    "Validated out-of-sample MAPE percentage for Production model",
    ["model_version"],
)
EVAL_DIR_ACC_GAUGE = Gauge(
    "mlflow_model_eval_dir_acc_pct",
    "Validated directional accuracy percentage for Production model",
    ["model_version"],
)
NAIVE_MAE_GAUGE = Gauge(
    "mlflow_model_naive_mae_idr",
    "Naive Random Walk baseline MAE threshold in IDR",
    ["model_version"],
)
LK01_MAE_THRESHOLD_GAUGE = Gauge(
    "mlflow_model_lk01_mae_threshold_idr",
    "LK-01 maximum allowable MAE SLA threshold (75 IDR)",
    ["model_version"],
)

_START_TIME = time.monotonic()
_PROC = psutil.Process(os.getpid()) if psutil is not None else None
if _PROC is not None:
    _PROC.cpu_percent(interval=None)


def _refresh_process_gauges(replica: str) -> None:
    UPTIME_SECONDS_GAUGE.labels(replica=replica).set(round(time.monotonic() - _START_TIME, 2))
    if _PROC is not None:
        cpu_pct = _PROC.cpu_percent(interval=None)
        mem_info = _PROC.memory_info()
        CPU_PERCENT_GAUGE.labels(replica=replica).set(round(float(cpu_pct), 2))
        MEMORY_RSS_BYTES_GAUGE.labels(replica=replica).set(float(mem_info.rss))
        MEMORY_PERCENT_GAUGE.labels(replica=replica).set(round(float(_PROC.memory_percent()), 3))


def _extract_lag1(body_bytes: bytes) -> Optional[float]:
    if not body_bytes:
        return None
    try:
        payload = json.loads(body_bytes.decode("utf-8"))
    except Exception:
        return None
    records = payload.get("dataframe_records") or payload.get("instances")
    if isinstance(records, list) and records and isinstance(records[0], dict):
        val = records[0].get("jual_lag_1")
        if val is not None:
            return float(val)
    split_data = payload.get("dataframe_split")
    if isinstance(split_data, dict):
        cols = split_data.get("columns") or []
        rows = split_data.get("data") or []
        if "jual_lag_1" in cols and rows:
            idx = cols.index("jual_lag_1")
            if idx < len(rows[0]):
                return float(rows[0][idx])
    return None


def _extract_prediction(resp_bytes: bytes) -> Optional[float]:
    if not resp_bytes:
        return None
    try:
        data = json.loads(resp_bytes.decode("utf-8"))
    except Exception:
        return None
    preds = data.get("predictions") if isinstance(data, dict) else data
    if isinstance(preds, list) and preds:
        return float(preds[0])
    return None


def instrument_app(app: FastAPI, replica_id: Optional[str] = None) -> FastAPI:
    """Attach Prometheus operational + model/drift/decay instrumentation to a FastAPI app."""
    if getattr(app.state, "_prometheus_instrumented", False):
        return app

    replica = replica_id or os.getenv("REPLICA_ID") or socket.gethostname()
    rolling_errors: Deque[float] = deque(maxlen=14)
    rolling_inputs: Deque[float] = deque(maxlen=60)

    EVAL_MAE_GAUGE.labels(model_version="v2").set(VALIDATED_TEST_MAE_IDR)
    EVAL_RMSE_GAUGE.labels(model_version="v2").set(VALIDATED_TEST_RMSE_IDR)
    EVAL_MAPE_GAUGE.labels(model_version="v2").set(VALIDATED_TEST_MAPE_PCT)
    EVAL_DIR_ACC_GAUGE.labels(model_version="v2").set(VALIDATED_DIR_ACC_PCT)
    NAIVE_MAE_GAUGE.labels(model_version="v2").set(NAIVE_RW_MAE_IDR)
    LK01_MAE_THRESHOLD_GAUGE.labels(model_version="v2").set(LK01_MAE_THRESHOLD_IDR)
    ROLLING_MAE_GAUGE.labels(replica=replica).set(VALIDATED_TEST_MAE_IDR)
    _refresh_process_gauges(replica)

    @app.middleware("http")
    async def prometheus_observability_middleware(request: Request, call_next):
        endpoint = request.url.path
        if endpoint == "/metrics":
            return await call_next(request)

        lag1_val: Optional[float] = None
        if request.method == "POST" and endpoint == "/invocations":
            req_body = await request.body()
            lag1_val = _extract_lag1(req_body)

            async def _replay_receive():
                return {"type": "http.request", "body": req_body, "more_body": False}

            request._receive = _replay_receive
            request._body = req_body

        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start

        REQUESTS_TOTAL.labels(
            method=request.method,
            endpoint=endpoint,
            status=str(response.status_code),
            replica=replica,
        ).inc()

        if request.method == "POST" and endpoint == "/invocations" and response.status_code == 200:
            INFERENCE_LATENCY_SECONDS.labels(replica=replica).observe(elapsed)
            resp_chunks = [chunk async for chunk in response.body_iterator]
            resp_bytes = b"".join(resp_chunks)
            pred_val = _extract_prediction(resp_bytes)

            if pred_val is not None:
                PREDICTION_IDR_GAUGE.labels(replica=replica).set(pred_val)
                PREDICTION_DISTRIBUTION_HIST.labels(replica=replica).observe(pred_val)
                pred_drift_pct = abs(pred_val - REF_TRAIN_MEAN_IDR) / REF_TRAIN_MEAN_IDR * 100.0
                PREDICTION_DRIFT_PCT_GAUGE.labels(replica=replica).set(round(pred_drift_pct, 4))

                if lag1_val is not None:
                    INPUT_JUAL_LAG1_GAUGE.labels(replica=replica).set(lag1_val)
                    PREDICTION_DELTA_GAUGE.labels(replica=replica).set(round(pred_val - lag1_val, 4))
                    zscore = abs(lag1_val - REF_TRAIN_MEAN_IDR) / REF_TRAIN_STD_IDR
                    INPUT_DRIFT_ZSCORE_GAUGE.labels(replica=replica).set(round(zscore, 4))

                    rolling_inputs.append(lag1_val)
                    INPUT_ROLLING_MEAN_GAUGE.labels(replica=replica).set(
                        round(float(statistics.fmean(rolling_inputs)), 2)
                    )
                    INPUT_ROLLING_MEDIAN_GAUGE.labels(replica=replica).set(
                        round(float(statistics.median(rolling_inputs)), 2)
                    )
                    std_val = statistics.stdev(rolling_inputs) if len(rolling_inputs) >= 2 else 0.0
                    INPUT_ROLLING_STD_GAUGE.labels(replica=replica).set(round(float(std_val), 2))
                    if len(rolling_inputs) >= 5:
                        INPUT_DRIFT_PSI_GAUGE.labels(replica=replica).set(compute_psi(rolling_inputs))

                actual_hdr = request.headers.get("x-actual-target")
                if actual_hdr is not None:
                    try:
                        actual_val = float(actual_hdr)
                        abs_err = abs(actual_val - pred_val)
                        ABS_ERROR_GAUGE.labels(replica=replica).set(round(abs_err, 4))
                        rolling_errors.append(abs_err)
                        ROLLING_MAE_GAUGE.labels(replica=replica).set(
                            round(sum(rolling_errors) / len(rolling_errors), 4)
                        )
                    except ValueError:
                        pass

            headers = {
                k: v for k, v in response.headers.items() if k.lower() != "content-length"
            }
            return Response(
                content=resp_bytes,
                status_code=response.status_code,
                headers=headers,
                media_type=response.media_type,
            )

        return response

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint() -> Response:
        _refresh_process_gauges(replica)
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.state._prometheus_instrumented = True
    return app


def create_monitored_app(model_path: str = DEFAULT_MODEL_PATH) -> FastAPI:
    from mlflow.pyfunc import scoring_server

    pyfunc_model = scoring_server.load_model_with_mlflow_config(model_path)
    base_app = scoring_server.init(pyfunc_model)
    return instrument_app(base_app)


if Path(DEFAULT_MODEL_PATH).exists():
    app = create_monitored_app(DEFAULT_MODEL_PATH)
else:  # pragma: no cover
    app = FastAPI(title="MLflow Model Observability Placeholder")
