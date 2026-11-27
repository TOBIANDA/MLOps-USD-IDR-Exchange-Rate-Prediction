"""
Prepare Local MLflow Model Registry (sqlite:///mlflow.db) for LK-10 Serving.

Registers Version 1 (Archived) and Version 2 (Production / @production, @champion)
of USD_IDR_Exchange_Rate_Regressor trained on the genuine 475-day Bank Indonesia dataset,
with `code_paths=[src]` bundled so `mlflow models serve` and `mlflow models build-docker`
are 100% self-contained. Also exports data/sample_serving_payload.json from 2026-11-20.
"""

import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import INFERENCE_FEATURE_COLS, build_inference_features
from src.models.delta_wrapper import DeltaForecastRegressor
from src.train import build_features, get_dvc_hash, load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("prepare_production_registry")
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "USD_IDR_Exchange_Rate_Prediction"
MODEL_NAME = "USD_IDR_Exchange_Rate_Regressor"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "usd_idr_raw.csv"
PAYLOAD_PATH = PROJECT_ROOT / "data" / "sample_serving_payload.json"


def _compute_metrics(model: DeltaForecastRegressor, X_train, y_train, X_test, y_test, y_base) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mape = float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100.0)
    r2 = float(r2_score(y_test, y_pred))

    actual_dir = np.sign(y_test - y_base)
    pred_dir = np.sign(y_pred - y_base)
    valid_mask = actual_dir != 0
    dir_acc = float(np.mean(actual_dir[valid_mask] == pred_dir[valid_mask]) * 100.0) if np.sum(valid_mask) > 0 else 50.0

    tscv = TimeSeriesSplit(n_splits=5)
    cv_rmses = []
    for tr_idx, val_idx in tscv.split(X_train):
        m_cv = clone(model)
        m_cv.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        p_val = m_cv.predict(X_train.iloc[val_idx])
        cv_rmses.append(float(np.sqrt(mean_squared_error(y_train[val_idx], p_val))))

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE_pct": round(mape, 3),
        "R2_Score": round(r2, 4),
        "Directional_Accuracy_pct": round(dir_acc, 1),
        "Train_RMSE": round(float(np.sqrt(mean_squared_error(y_train, y_train_pred))), 2),
        "CV_5Fold_RMSE": round(float(np.mean(cv_rmses)), 2),
    }


def prepare_local_production_registry(reset: bool = True) -> Dict[str, Any]:
    db_file = PROJECT_ROOT / "mlflow.db"
    mlruns_dir = PROJECT_ROOT / "mlruns"
    if reset:
        if db_file.exists():
            db_file.unlink()
        if mlruns_dir.exists():
            shutil.rmtree(mlruns_dir, ignore_errors=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    raw_df = load_dataset(DATA_PATH, use_db_fallback=True)
    dvc_hash = get_dvc_hash()
    data_version_tag = f"v3.0-bi-real-{len(raw_df)}d"
    featured_df, feature_cols = build_features(raw_df)

    test_size = 30
    train_df = featured_df.iloc[:-test_size].copy()
    test_df = featured_df.iloc[-test_size:].copy()

    X_train = train_df[feature_cols]
    y_train = train_df["target_jual"].values
    X_test = test_df[feature_cols]
    y_test = test_df["target_jual"].values
    y_base = test_df["jual"].values

    candidates = [
        {
            "run_name": "Run_4_GradientBoosting_Champion_v1",
            "params": {
                "n_estimators": 20,
                "learning_rate": 0.03,
                "max_depth": 2,
                "subsample": 0.8,
                "min_samples_leaf": 15,
                "loss": "huber",
                "random_state": 42,
            },
            "stage": "Archived",
            "alias": "archived",
            "desc": "Version 1 Baseline Delta GradientBoosting (n=20, lr=0.03, depth=2, loss=huber) on genuine BI data.",
        },
        {
            "run_name": "Run_5_GradientBoosting_Tuned_v2",
            "params": {
                "n_estimators": 30,
                "learning_rate": 0.05,
                "max_depth": 2,
                "subsample": 0.8,
                "min_samples_leaf": 15,
                "loss": "huber",
                "random_state": 42,
            },
            "stage": "Production",
            "alias": "production",
            "desc": "Version 2 Tuned Production Delta GradientBoosting (n=30, lr=0.05, depth=2, loss=huber) self-contained for MLflow serving.",
        },
    ]

    versions_info = []
    prod_model_uri = f"models:/{MODEL_NAME}/Production"

    for cfg in candidates:
        model = DeltaForecastRegressor(GradientBoostingRegressor(**cfg["params"]))
        model.fit(X_train, y_train)
        metrics = _compute_metrics(model, X_train, y_train, X_test, y_test, y_base)
        y_train_pred = model.predict(X_train)
        signature = infer_signature(X_train, y_train_pred)

        with mlflow.start_run(run_name=cfg["run_name"]) as run:
            mlflow.set_tag("data.dvc_hash", dvc_hash)
            mlflow.set_tag("data.version", data_version_tag)
            mlflow.set_tag("self_contained_code", "src")
            mlflow.log_params({
                "model_type": "DeltaGradientBoostingRegressor",
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "features_count": len(feature_cols),
                **cfg["params"],
            })
            mlflow.log_metrics(metrics)

            info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                code_paths=[str(PROJECT_ROOT / "src")],
                signature=signature,
                input_example=X_train.iloc[:2],
                serialization_format="cloudpickle",
                registered_model_name=MODEL_NAME,
            )
            ver = str(info.registered_model_version)
            client.update_model_version(name=MODEL_NAME, version=ver, description=cfg["desc"])
            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=ver,
                stage=cfg["stage"],
                archive_existing_versions=False,
            )
            client.set_registered_model_alias(MODEL_NAME, cfg["alias"], int(ver))
            if cfg["stage"] == "Production":
                client.set_registered_model_alias(MODEL_NAME, "champion", int(ver))
                client.set_model_version_tag(MODEL_NAME, ver, "dvc_data_hash", dvc_hash)
                client.set_model_version_tag(MODEL_NAME, ver, "mae_idr", str(metrics["MAE"]))
                client.set_model_version_tag(MODEL_NAME, ver, "rmse_idr", str(metrics["RMSE"]))

            versions_info.append({
                "version": int(ver),
                "run_id": run.info.run_id,
                "stage": cfg["stage"],
                "alias": cfg["alias"],
                "source": info.model_uri,
                "metrics": metrics,
            })

    # Export exact genuine BI inference payload (2026-11-20)
    inf_df = build_inference_features(raw_df)
    latest_row = inf_df.iloc[-1]
    record = {}
    for col in INFERENCE_FEATURE_COLS:
        val = latest_row[col]
        record[col] = float(int(val)) if col == "day_of_week" else round(float(val), 2)

    payload = {"dataframe_records": [record]}
    PAYLOAD_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Verify self-contained pyfunc load & prediction
    loaded = mlflow.pyfunc.load_model(prod_model_uri)
    import pandas as pd
    pred_val = float(loaded.predict(pd.DataFrame(payload["dataframe_records"]))[0])

    mv_prod = client.get_latest_versions(MODEL_NAME, stages=["Production"])[0]
    mlmodel_files = list((PROJECT_ROOT / "mlruns").rglob("MLmodel"))
    mlmodel_text = mlmodel_files[-1].read_text(encoding="utf-8") if mlmodel_files else ""

    return {
        "tracking_uri": TRACKING_URI,
        "model_name": MODEL_NAME,
        "production_version": int(mv_prod.version),
        "production_stage": mv_prod.current_stage,
        "production_source": mv_prod.source,
        "payload_date": str(latest_row["tgl"].date()),
        "payload": payload,
        "verified_prediction": round(pred_val, 2),
        "has_code_bundle": "code: code" in mlmodel_text,
        "versions": versions_info,
    }


if __name__ == "__main__":
    summary = prepare_local_production_registry(reset=True)
    print(json.dumps(summary, indent=2))
