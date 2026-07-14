from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras

from src.api.inference import inference_service
from src.api.main import app
from src.api.schemas import PredictRequest
from src.artifacts.load import ArtifactBundle


@pytest.fixture
def mock_model_bundle():
    """Cria um modelo pequeno para os testes da API."""

    lookback = 10

    model = keras.Sequential(
        [
            keras.layers.Input(
                shape=(lookback, 1)
            ),
            keras.layers.LSTM(8),
            keras.layers.Dense(1),
        ]
    )

    scaler = MinMaxScaler()

    scaler.fit(
        np.array(
            [
                [90.0],
                [100.0],
                [110.0],
            ]
        )
    )

    metadata = {
        "symbol": "TST",
        "lookback": lookback,
        "forecast_horizon": 1,
        "model_version": "test",
        "metrics": {
            "mae": 1.0,
            "rmse": 2.0,
            "mape": 1.5,
        },
    }

    bundle = ArtifactBundle(
        model=model,
        scaler=scaler,
        metadata=metadata,
    )

    return bundle, lookback


@pytest.fixture
def client(mock_model_bundle):
    """Cria um cliente HTTP usando artefatos simulados."""

    bundle, _ = mock_model_bundle

    inference_service._bundle = bundle
    inference_service._last_inference_ms = 1.0

    test_client = TestClient(app)

    yield test_client

    test_client.close()
    inference_service._bundle = None


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "version": "1.0.0",
    }


def test_ready(client):
    response = client.get("/ready")

    assert response.status_code == 200

    assert response.json() == {
        "ready": True,
        "model_loaded": True,
        "symbol": "TST",
    }


def test_ready_without_loaded_model(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        inference_service,
        "_bundle",
        None,
    )

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Modelo não carregado"
    )


def test_metadata(client):
    response = client.get("/metadata")

    assert response.status_code == 200

    data = response.json()

    assert data["model_version"] == "test"
    assert data["symbol"] == "TST"
    assert data["lookback"] == 10
    assert data["forecast_horizon"] == 1

    assert data["metrics"] == {
        "mae": 1.0,
        "rmse": 2.0,
        "mape": 1.5,
    }


def test_openapi_document(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    document = response.json()

    assert document["info"]["title"] == (
        "Tech Challenge — "
        "LSTM Stock Prediction API"
    )

    assert "/predict" in document["paths"]
    assert "/health" in document["paths"]
    assert "/ready" in document["paths"]
    assert "/metadata" in document["paths"]


def test_favicon(client):
    response = client.get("/favicon.ico")

    assert response.status_code == 200

    assert response.headers[
        "content-type"
    ].startswith("image/")


def test_predict_insufficient_window(client):
    response = client.post(
        "/predict",
        json={
            "close": [100.0] * 5,
            "steps": 1,
        },
    )

    assert response.status_code == 400
    assert "Janela insuficiente" in (
        response.json()["detail"]
    )


def test_predict_success(
    client,
    mock_model_bundle,
):
    _, lookback = mock_model_bundle

    close = [
        100.0 + index * 0.01
        for index in range(lookback)
    ]

    response = client.post(
        "/predict",
        json={
            "close": close,
            "steps": 1,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["symbol"] == "TST"
    assert data["horizon"] == 1
    assert data["lookback_used"] == lookback
    assert data["currency"] == "USD"

    assert len(data["predictions"]) == 1
    assert np.isfinite(
        data["predictions"][0]
    )

    generated_at = datetime.fromisoformat(
        data["generated_at"]
    )

    assert generated_at.tzinfo is not None


def test_predict_rejects_unsupported_horizon(
    client,
    mock_model_bundle,
):
    _, lookback = mock_model_bundle

    response = client.post(
        "/predict",
        json={
            "close": [100.0] * lookback,
            "steps": 2,
        },
    )

    assert response.status_code == 400

    assert (
        "suporta no máximo 1 passo"
        in response.json()["detail"]
    )


@pytest.mark.parametrize(
    "invalid_price",
    [
        0.0,
        -1.0,
    ],
)
def test_predict_rejects_non_positive_prices(
    client,
    mock_model_bundle,
    invalid_price,
):
    _, lookback = mock_model_bundle

    close = [100.0] * lookback
    close[0] = invalid_price

    response = client.post(
        "/predict",
        json={
            "close": close,
            "steps": 1,
        },
    )

    assert response.status_code == 422

    assert (
        "Todos os preços close devem ser positivos"
        in response.text
    )


def test_predict_rejects_missing_close(client):
    response = client.post(
        "/predict",
        json={
            "steps": 1,
        },
    )

    assert response.status_code == 422

    detail = response.json()["detail"]

    assert detail[0]["loc"] == [
        "body",
        "close",
    ]


@pytest.mark.parametrize(
    "invalid_price",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_schema_rejects_non_finite_prices(
    invalid_price,
):
    with pytest.raises(
        ValidationError,
        match="números finitos",
    ):
        PredictRequest(
            close=[
                100.0,
                invalid_price,
            ],
            steps=1,
        )


def test_predict_rejects_too_many_prices(client):
    response = client.post(
        "/predict",
        json={
            "close": [100.0] * 10001,
            "steps": 1,
        },
    )

    assert response.status_code == 422

    assert (
        "Máximo de 10000 pontos"
        in response.text
    )


def test_metrics_endpoint(client):
    response = client.get("/metrics")

    assert response.status_code == 200

    expected_metrics = [
        "http_requests_total",
        "http_request_duration_seconds",
        "predict_inference_duration_seconds",
        "app_process_resident_memory_bytes",
    ]

    for metric_name in expected_metrics:
        assert metric_name in response.text


def test_request_id_header(client):
    response = client.get("/health")

    assert response.status_code == 200

    request_id = response.headers.get(
        "X-Request-ID"
    )

    assert request_id is not None
    assert len(request_id) > 0