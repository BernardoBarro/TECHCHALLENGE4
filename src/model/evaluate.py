"""Métricas MAE, RMSE e MAPE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras


def inverse_scale_predictions(
    y_scaled: np.ndarray,
    scaler: MinMaxScaler,
) -> np.ndarray:
    flat = y_scaled.reshape(-1, 1)
    return scaler.inverse_transform(flat).flatten()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> dict[str, float]:
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def evaluate_model(
    model: keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: MinMaxScaler,
) -> dict[str, float]:
    y_pred_scaled = model.predict(X_test, verbose=0)
    y_true = inverse_scale_predictions(y_test, scaler)
    y_pred = inverse_scale_predictions(y_pred_scaled, scaler)
    return compute_metrics(y_true, y_pred)


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
