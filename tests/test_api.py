"""
Unit tests for FastAPI serving layer.
"""

import pytest
from fastapi.testclient import TestClient
from src.api.app import MODEL_PATH, app
from src.models.trainer import train_and_evaluate

client = TestClient(app)


@pytest.fixture(autouse=True, scope="module")
def ensure_model_exists():
    """Bootstrap local model artifact on clean CI checkouts if DVC model is absent."""
    if not MODEL_PATH.exists():
        train_and_evaluate(test_days=10)

def test_api_root():
    res = client.get("/")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "online"

def test_api_health():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] in ("healthy", "degraded")
    assert "database_records_count" in data

def test_api_metadata():
    res = client.get("/metadata")
    assert res.status_code == 200
    data = res.json()
    assert "candidate_model" in data or "evaluation_period_days" in data

def test_api_predict():
    res = client.get("/predict")
    assert res.status_code == 200
    data = res.json()
    assert "prediction" in data
    assert data["prediction"]["kurs_jual"] > 10000.0, "Kurs USD should be realistic value (> 10000 IDR)"


def test_api_post_predict():
    payload = {
        "features": {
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
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["prediction"] > 10000.0
