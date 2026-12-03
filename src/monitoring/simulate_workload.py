"""
Genuine Bank Indonesia Historical Workload Simulator & Observability Verifier (LK-11).

Replays real historical Bank Indonesia USD/IDR business days chronologically against the
3-replica MLflow Model Serving cluster (via http://localhost:8080/invocations), sending
X-Actual-Target on closed historical dates so Prometheus & Grafana track real Throughput,
P50/P95 Latency, CPU/RAM, Covariate Shift Z-Score, and Online Rolling MAE without synthetic data.
"""

import argparse
from collections import Counter
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import INFERENCE_FEATURE_COLS, build_inference_features

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "usd_idr_raw.csv"


def load_genuine_bi_replay_records(window_days: int = 120) -> List[Dict[str, Any]]:
    raw_df = pd.read_csv(DATA_PATH)
    feat_df = build_inference_features(raw_df)
    feat_df["target_jual"] = feat_df["jual"].shift(-1)

    tail_df = feat_df.iloc[-window_days:].reset_index(drop=True)
    records = []
    for idx, row in tail_df.iterrows():
        feat_payload = {}
        for col in INFERENCE_FEATURE_COLS:
            val = row[col]
            feat_payload[col] = float(int(val)) if col == "day_of_week" else round(float(val), 2)
        target = None if pd.isna(row["target_jual"]) else round(float(row["target_jual"]), 2)
        records.append({
            "date": str(row["tgl"].date()),
            "payload": {"dataframe_records": [feat_payload]},
            "actual_target": target,
            "jual_lag_1": feat_payload["jual_lag_1"],
        })
    return records


def query_promql(prom_url: str, expr: str) -> Any:
    resp = requests.get(f"{prom_url}/api/v1/query", params={"query": expr}, timeout=10)
    resp.raise_for_status()
    return resp.json().get("data", {}).get("result", [])


def run_simulation(
    invocations_url: str = "http://localhost:8080/invocations",
    prometheus_url: str = "http://localhost:9090",
    duration_seconds: int = 65,
    window_days: int = 120,
    output_path: str = "",
) -> Dict[str, Any]:
    replay = load_genuine_bi_replay_records(window_days=window_days)
    total_requests = len(replay) * 2
    interval = max(0.05, float(duration_seconds) / float(total_requests))

    upstream_counts: Counter[str] = Counter()
    latencies_ms: List[float] = []
    status_counts: Counter[int] = Counter()
    last_pred = None
    last_date = None

    print(
        f"Starting genuine BI workload simulation: {total_requests} requests over ~{duration_seconds}s "
        f"({len(replay)} real BI business days: {replay[0]['date']} -> {replay[-1]['date']})"
    )

    started_at = time.monotonic()
    for step_idx in range(total_requests):
        item = replay[step_idx % len(replay)]
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if item["actual_target"] is not None:
            headers["X-Actual-Target"] = str(item["actual_target"])

        t0 = time.perf_counter()
        resp = requests.post(invocations_url, json=item["payload"], headers=headers, timeout=15)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        status_counts[resp.status_code] += 1

        upstream = resp.headers.get("X-Upstream-Addr", "unknown")
        upstream_counts[upstream] += 1
        if resp.status_code == 200:
            last_pred = float(resp.json()["predictions"][0])
            last_date = item["date"]

        if (step_idx + 1) % 40 == 0 or (step_idx + 1) == total_requests:
            print(
                f"  [{step_idx + 1}/{total_requests}] date={item['date']} lag1={item['jual_lag_1']:.2f} "
                f"pred={last_pred:.2f} upstream={upstream} latency={dt_ms:.2f}ms"
            )
        time.sleep(interval)

    elapsed_total = round(time.monotonic() - started_at, 2)
    time.sleep(6.0)  # allow final Prometheus 5s scrape cycle to ingest

    targets_resp = requests.get(f"{prometheus_url}/api/v1/targets", timeout=10).json()
    active_targets = targets_resp.get("data", {}).get("activeTargets", [])
    targets_summary = [
        {
            "job": t.get("labels", {}).get("job"),
            "instance": t.get("labels", {}).get("instance"),
            "health": t.get("health"),
            "scrapeUrl": t.get("scrapeUrl"),
            "lastScrapeDuration": t.get("lastScrapeDuration"),
        }
        for t in active_targets
    ]

    promql_checks = {
        "active_replicas": query_promql(prometheus_url, 'count(up{job="mlflow-model-api"} == 1)'),
        "requests_per_replica": query_promql(
            prometheus_url, 'sum by (instance) (mlflow_model_requests_total{endpoint="/invocations"})'
        ),
        "p95_latency_ms": query_promql(
            prometheus_url,
            "histogram_quantile(0.95, sum by (le) (rate(mlflow_model_inference_latency_seconds_bucket[2m]))) * 1000",
        ),
        "rolling_mae_idr": query_promql(prometheus_url, "avg(mlflow_model_rolling_mae_idr)"),
        "input_drift_zscore": query_promql(prometheus_url, "max(mlflow_model_input_drift_zscore)"),
        "latest_prediction_idr": query_promql(prometheus_url, "avg(mlflow_model_prediction_idr)"),
        "memory_rss_mb": query_promql(prometheus_url, "mlflow_model_memory_rss_bytes / 1024 / 1024"),
    }

    sorted_lats = sorted(latencies_ms)
    p95_client_ms = sorted_lats[int(0.95 * (len(sorted_lats) - 1))] if sorted_lats else 0.0

    summary = {
        "total_requests": total_requests,
        "elapsed_seconds": elapsed_total,
        "http_200_count": status_counts.get(200, 0),
        "upstream_distribution": dict(sorted(upstream_counts.items())),
        "distinct_upstreams": len(upstream_counts),
        "client_latency_ms": {
            "mean": round(sum(latencies_ms) / len(latencies_ms), 2),
            "p95": round(p95_client_ms, 2),
            "max": round(max(latencies_ms), 2),
        },
        "last_replayed_date": last_date,
        "last_prediction_idr": round(last_pred, 4) if last_pred is not None else None,
        "prometheus_targets": targets_summary,
        "promql_snapshots": promql_checks,
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate genuine BI workload against 3 MLflow model replicas.")
    parser.add_argument("--duration", type=int, default=65)
    parser.add_argument("--window-days", type=int, default=120)
    parser.add_argument("--output", type=str, default="scratch/lk11_verification_outputs.json")
    args = parser.parse_args()

    summary = run_simulation(
        duration_seconds=args.duration,
        window_days=args.window_days,
        output_path=args.output,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
