"""Testes da API REST."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras

from src.api.inference import inference_service
from src.api.main import app
from src.artifacts.load import ArtifactBundle


@pytest.fixture
def mock_model_bundle():
    lookback = 10
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(lookback, 1)),
            keras.layers.LSTM(8),
            keras.layers.Dense(1),
        ]
    )
    scaler = MinMaxScaler()
    scaler.fit(np.array([[90.0], [100.0], [110.0]]))
    metadata = {
        "symbol": "TST",
        "lookback": lookback,
        "forecast_horizon": 1,
        "model_version": "test",
    }
    bundle = ArtifactBundle(model=model, scaler=scaler, metadata=metadata)
    return bundle, lookback


@pytest.fixture
def client(mock_model_bundle):
    bundle, _ = mock_model_bundle
    inference_service._bundle = bundle
    inference_service._last_inference_ms = 1.0
    yield TestClient(app)
    inference_service._bundle = None


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_favicon(client):
    r = client.get("/favicon.ico")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/")


def test_predict_insufficient_window(client):
    r = client.post("/predict", json={"close": [1.0] * 5, "steps": 1})
    assert r.status_code == 400


def test_predict_success(client, mock_model_bundle):
    _, lookback = mock_model_bundle
    close = [100.0 + i * 0.01 for i in range(lookback)]
    r = client.post("/predict", json={"close": close, "steps": 1})
    assert r.status_code == 200
    data = r.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1
    assert data["symbol"] == "TST"


def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "http_requests_total" in r.text or "process_resident_memory" in r.text
