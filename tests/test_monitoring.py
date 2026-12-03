"""Unit tests for LK-11 Prometheus metrics exporter and observability instrumentation."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.app import app as fastapi_app
from src.monitoring.mlflow_metrics_app import (
    REF_TRAIN_MEAN_IDR,
    REF_TRAIN_STD_IDR,
    instrument_app,
)


def _create_dummy_scoring_app() -> FastAPI:
    dummy = FastAPI()

    @dummy.get("/ping")
    async def ping():
        return {"status": "ok"}

    @dummy.post("/invocations")
    async def invocations(payload: dict):
        row = payload["dataframe_records"][0]
        pred = float(row["jual_lag_1"]) + 8.26
        return {"predictions": [pred]}

    return instrument_app(dummy, replica_id="test-replica-1")


def test_mlflow_metrics_endpoint_exposes_operational_and_drift_series():
    test_app = _create_dummy_scoring_app()
    client = TestClient(test_app)

    payload = {
        "dataframe_records": [
            {
                "jual_lag_1": 18360.35,
                "jual_lag_2": 18343.26,
                "jual_lag_3": 18355.32,
                "jual_lag_5": 18309.09,
                "jual_ma_3": 18352.98,
                "jual_ma_5": 18341.85,
                "jual_diff_1": 17.09,
                "day_of_week": 4.0,
                "spread_lag_1": 182.7,
            }
        ]
    }
    resp = client.post(
        "/invocations",
        json=payload,
        headers={"X-Actual-Target": "18372.00"},
    )
    assert resp.status_code == 200
    assert abs(resp.json()["predictions"][0] - 18368.61) < 1e-6

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    body = metrics_resp.text

    expected_metrics = [
        "mlflow_model_requests_total",
        "mlflow_model_inference_latency_seconds",
        "mlflow_model_cpu_percent",
        "mlflow_model_memory_rss_bytes",
        "mlflow_model_prediction_idr",
        "mlflow_model_input_jual_lag1_idr",
        "mlflow_model_input_drift_zscore",
        "mlflow_model_rolling_mae_idr",
        "mlflow_model_lk01_mae_threshold_idr",
    ]
    for metric in expected_metrics:
        assert metric in body, f"Missing Prometheus metric: {metric}"

    expected_z = round(abs(18360.35 - REF_TRAIN_MEAN_IDR) / REF_TRAIN_STD_IDR, 4)
    assert f'replica="test-replica-1"}} {expected_z}' in body


def test_fastapi_service_exposes_metrics():
    client = TestClient(fastapi_app)
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "fastapi_service_requests_total" in res.text
    assert "fastapi_service_latency_seconds" in res.text
