"""Unit tests for LK-11 Prometheus metrics exporter, drift calculation, and DeltaForecastRegressor."""

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from src.api.app import app as fastapi_app
from src.models.delta_wrapper import DeltaForecastRegressor
from src.monitoring.mlflow_metrics_app import (
    REF_TRAIN_MEAN_IDR,
    REF_TRAIN_STD_IDR,
    _extract_lag1,
    instrument_app,
)


def _create_dummy_scoring_app(replica_id: str = "test-replica-1") -> FastAPI:
    dummy = FastAPI()

    @dummy.get("/ping")
    async def ping():
        return {"status": "ok"}

    @dummy.post("/invocations")
    async def invocations(payload: dict):
        row = payload["dataframe_records"][0]
        pred = float(row["jual_lag_1"]) + 8.26
        return {"predictions": [pred]}

    return instrument_app(dummy, replica_id=replica_id)


def test_mlflow_metrics_endpoint_exposes_operational_and_drift_series():
    test_app = _create_dummy_scoring_app("test-replica-1")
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
        "mlflow_model_input_rolling_mean_idr",
        "mlflow_model_input_rolling_median_idr",
        "mlflow_model_input_rolling_std_idr",
        "mlflow_model_rolling_mae_idr",
        "mlflow_model_lk01_mae_threshold_idr",
    ]
    for metric in expected_metrics:
        assert metric in body, f"Missing Prometheus metric: {metric}"

    expected_z = round(abs(18360.35 - REF_TRAIN_MEAN_IDR) / REF_TRAIN_STD_IDR, 4)
    assert f'replica="test-replica-1"}} {expected_z}' in body


def test_extract_lag1_supports_dataframe_split_and_rolling_mae_updates():
    split_bytes = b'{"dataframe_split": {"columns": ["jual_lag_1", "day_of_week"], "data": [[18100.5, 2.0]]}}'
    assert _extract_lag1(split_bytes) == 18100.5

    test_app = _create_dummy_scoring_app("test-replica-rolling")
    client = TestClient(test_app)
    for actual_target in (18378.61, 18388.61):
        resp = client.post(
            "/invocations",
            json={"dataframe_records": [{"jual_lag_1": 18360.35}]},
            headers={"X-Actual-Target": str(actual_target)},
        )
        assert resp.status_code == 200
    metrics_text = client.get("/metrics").text
    # Errors are |18378.61 - 18368.61| = 10.0 and |18388.61 - 18368.61| = 20.0 -> mean = 15.0
    assert 'mlflow_model_rolling_mae_idr{replica="test-replica-rolling"} 15.0' in metrics_text


def test_delta_forecast_regressor_predicts_level_from_lag1():
    from pathlib import Path
    from src.train import build_features, load_dataset

    raw_df = load_dataset(Path("data/raw/usd_idr_raw.csv"), use_db_fallback=True)
    feat_df, feature_cols = build_features(raw_df)
    X_train = feat_df.iloc[:-10][feature_cols]
    y_train = feat_df.iloc[:-10]["target_jual"].values
    X_val = feat_df.iloc[-10:][feature_cols]
    y_val = feat_df.iloc[-10:]["target_jual"].values

    model = DeltaForecastRegressor(
        GradientBoostingRegressor(n_estimators=20, max_depth=2, loss="huber", random_state=42)
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    assert preds.shape == (10,)
    mae = float(np.mean(np.abs(preds - y_val)))
    assert mae < 75.0, f"DeltaForecastRegressor MAE exceeded LK-01 threshold: {mae:.2f}"


def test_fastapi_service_exposes_metrics():
    client = TestClient(fastapi_app)
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "fastapi_service_requests_total" in res.text
    assert "fastapi_service_latency_seconds" in res.text


def test_drift_trigger_policy_decisions():
    from src.monitoring.drift_trigger import evaluate_trigger_policy

    healthy = evaluate_trigger_policy(1.1, 31.5, 12.0, 3)
    assert healthy["action"] == "HEALTHY"
    assert not healthy["should_retrain"]

    drift_only = evaluate_trigger_policy(2.29, 31.9, 9.8, 3)
    assert drift_only["action"] == "DRIFT_WARNING_MONITOR"
    assert not drift_only["should_retrain"]

    retrain_decay = evaluate_trigger_policy(2.29, 38.5, 10.0, 3)
    assert retrain_decay["action"] == "RETRAIN_REQUIRED"
    assert retrain_decay["should_retrain"]

    retrain_mae = evaluate_trigger_policy(0.9, 80.0, 10.0, 3)
    assert retrain_mae["action"] == "RETRAIN_REQUIRED"
    assert retrain_mae["should_retrain"]

    scale_up = evaluate_trigger_policy(1.0, 30.0, 125.0, 3)
    assert scale_up["action"] == "SCALE_UP_REQUIRED"


def test_observability_and_pipeline_configs_valid():
    import json
    from pathlib import Path
    import yaml

    prom = yaml.safe_load(Path("prometheus.yml").read_text(encoding="utf-8"))
    assert "alert_rules.yml" in prom.get("rule_files", [])

    alerts = yaml.safe_load(Path("alert_rules.yml").read_text(encoding="utf-8"))
    alert_names = {r["alert"] for r in alerts["groups"][0]["rules"]}
    assert {
        "USDIDRDataDriftDetected",
        "USDIDRDataDriftPSIDetected",
        "USDIDRHighErrorRate",
        "USDIDRModelDecayRollingMAE",
        "USDIDRHighInferenceLatencySLA",
        "MLflowModelReplicaDown",
    }.issubset(alert_names)

    dvc_cfg = yaml.safe_load(Path("dvc.yaml").read_text(encoding="utf-8"))
    assert {"preprocess", "train", "evaluate"}.issubset(dvc_cfg.get("stages", {}).keys())

    dash = json.loads(
        Path("grafana/dashboards/mlops_usd_idr_observability.json").read_text(encoding="utf-8")
    )
    assert len(dash["panels"]) == 15


def test_psi_computation_and_exporter_updates_after_five_samples():
    from src.monitoring.mlflow_metrics_app import compute_psi

    # Shifted values well above 17,998.54 top decile edge -> PSI > 0.2
    shifted_psi = compute_psi([18300.0, 18320.0, 18340.0, 18350.0, 18360.35])
    assert shifted_psi > 0.2

    test_app = _create_dummy_scoring_app("test-replica-psi")
    client = TestClient(test_app)
    for val in (18300.0, 18320.0, 18340.0, 18350.0, 18360.35):
        r = client.post("/invocations", json={"dataframe_records": [{"jual_lag_1": val}]})
        assert r.status_code == 200
    body = client.get("/metrics").text
    assert 'mlflow_model_input_drift_psi{replica="test-replica-psi"}' in body
    assert 'mlflow_model_input_rolling_mean_idr{replica="test-replica-psi"}' in body
