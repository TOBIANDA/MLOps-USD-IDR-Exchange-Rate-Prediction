"""
Closed-Loop Drift & Model Decay Trigger Controller (LK-11 -> LK-08 Continuous Training).

Queries Prometheus API for live Covariate Shift Z-Score, Online Rolling MAE, P95 Latency,
replica health, and firing alert rules. Evaluates LK-01 thresholds and optionally triggers
the automated retraining + evaluation + Staging registration pipeline.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_ZSCORE_THRESHOLD = 2.0
DEFAULT_NAIVE_MAE_IDR = 34.94
DEFAULT_LK01_MAE_LIMIT_IDR = 75.0
DEFAULT_LATENCY_SLA_MS = 100.0
DEFAULT_MIN_REPLICAS = 3


def query_scalar(prom_url: str, expr: str) -> Optional[float]:
    resp = requests.get(f"{prom_url}/api/v1/query", params={"query": expr}, timeout=10)
    resp.raise_for_status()
    results = resp.json().get("data", {}).get("result", [])
    if not results:
        return None
    try:
        val = float(results[0]["value"][1])
        return None if val != val else val  # filter NaN
    except (KeyError, ValueError, TypeError):
        return None


def fetch_active_alerts(prom_url: str) -> List[Dict[str, Any]]:
    resp = requests.get(f"{prom_url}/api/v1/alerts", timeout=10)
    resp.raise_for_status()
    alerts = resp.json().get("data", {}).get("alerts", [])
    return [
        {
            "name": a.get("labels", {}).get("alertname"),
            "severity": a.get("labels", {}).get("severity"),
            "state": a.get("state"),
            "summary": a.get("annotations", {}).get("summary"),
        }
        for a in alerts
    ]


def evaluate_trigger_policy(
    drift_zscore: Optional[float],
    rolling_mae_idr: Optional[float],
    p95_latency_ms: Optional[float],
    active_replicas: Optional[float],
    zscore_threshold: float = DEFAULT_ZSCORE_THRESHOLD,
    naive_mae_idr: float = DEFAULT_NAIVE_MAE_IDR,
    lk01_mae_limit_idr: float = DEFAULT_LK01_MAE_LIMIT_IDR,
    latency_sla_ms: float = DEFAULT_LATENCY_SLA_MS,
    min_replicas: int = DEFAULT_MIN_REPLICAS,
) -> Dict[str, Any]:
    drift_breach = drift_zscore is not None and drift_zscore > zscore_threshold
    mae_limit_breach = rolling_mae_idr is not None and rolling_mae_idr > lk01_mae_limit_idr
    naive_hurdle_breach = rolling_mae_idr is not None and rolling_mae_idr > naive_mae_idr
    latency_breach = p95_latency_ms is not None and p95_latency_ms > latency_sla_ms
    replica_breach = active_replicas is not None and active_replicas < min_replicas

    reasons: List[str] = []
    if drift_breach:
        reasons.append(f"Data Drift Z-Score {drift_zscore:.2f} > {zscore_threshold:.1f}")
    if mae_limit_breach:
        reasons.append(f"Rolling MAE {rolling_mae_idr:.2f} IDR > LK-01 limit {lk01_mae_limit_idr:.1f} IDR")
    elif naive_hurdle_breach:
        reasons.append(f"Rolling MAE {rolling_mae_idr:.2f} IDR > Naive RW hurdle {naive_mae_idr:.2f} IDR")
    if latency_breach:
        reasons.append(f"P95 Latency {p95_latency_ms:.2f} ms > SLA {latency_sla_ms:.1f} ms")
    if replica_breach:
        reasons.append(f"Active replicas {int(active_replicas)} < {min_replicas}")

    if mae_limit_breach or (drift_breach and naive_hurdle_breach):
        action = "RETRAIN_REQUIRED"
    elif replica_breach or latency_breach:
        action = "SCALE_UP_REQUIRED"
    elif drift_breach:
        action = "DRIFT_WARNING_MONITOR"
    else:
        action = "HEALTHY"

    return {
        "action": action,
        "should_retrain": action == "RETRAIN_REQUIRED",
        "metrics": {
            "drift_zscore": round(drift_zscore, 4) if drift_zscore is not None else None,
            "rolling_mae_idr": round(rolling_mae_idr, 4) if rolling_mae_idr is not None else None,
            "p95_latency_ms": round(p95_latency_ms, 2) if p95_latency_ms is not None else None,
            "active_replicas": int(active_replicas) if active_replicas is not None else None,
        },
        "checks": {
            "drift_breach": drift_breach,
            "mae_limit_breach": mae_limit_breach,
            "naive_hurdle_breach": naive_hurdle_breach,
            "latency_breach": latency_breach,
            "replica_breach": replica_breach,
        },
        "reasons": reasons,
    }


def run_closed_loop_check(
    prom_url: str = "http://localhost:9090",
    execute_retrain: bool = False,
    tracking_uri: str = "sqlite:///mlflow.db",
) -> Dict[str, Any]:
    drift_z = query_scalar(prom_url, "max(mlflow_model_input_drift_zscore)")
    rolling_mae = query_scalar(prom_url, "avg(mlflow_model_rolling_mae_idr)")
    p95_ms = query_scalar(
        prom_url,
        "histogram_quantile(0.95, sum by (le) (rate(mlflow_model_inference_latency_seconds_bucket[2m]))) * 1000",
    )
    replicas = query_scalar(prom_url, 'count(up{job="mlflow-model-api"} == 1)')
    alerts = fetch_active_alerts(prom_url)

    decision = evaluate_trigger_policy(
        drift_zscore=drift_z,
        rolling_mae_idr=rolling_mae,
        p95_latency_ms=p95_ms,
        active_replicas=replicas,
    )
    decision["prometheus_alerts"] = alerts
    decision["retrain_executed"] = False

    if execute_retrain and decision["should_retrain"]:
        cmds = [
            [sys.executable, str(PROJECT_ROOT / "train.py"), "--tracking-uri", tracking_uri, "--no-register"],
            [sys.executable, str(PROJECT_ROOT / "src" / "evaluate_model.py")],
            [sys.executable, str(PROJECT_ROOT / "src" / "register_staging.py"), "--tracking-uri", tracking_uri],
        ]
        for cmd in cmds:
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
        decision["retrain_executed"] = True

    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop Prometheus drift/decay trigger controller.")
    parser.add_argument("--prometheus-url", type=str, default="http://localhost:9090")
    parser.add_argument("--execute", action="store_true", help="Automatically trigger retraining if RETRAIN_REQUIRED.")
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db")
    args = parser.parse_args()

    result = run_closed_loop_check(
        prom_url=args.prometheus_url,
        execute_retrain=args.execute,
        tracking_uri=args.tracking_uri,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
