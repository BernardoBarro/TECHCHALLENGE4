"""Inferência offline e online com o modelo treinado."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras


def predict_close(
    close_prices: list[float],
    model: keras.Model,
    scaler: MinMaxScaler,
    lookback: int,
    steps: int = 1,
) -> list[float]:
    if len(close_prices) < lookback:
        raise ValueError(f"Série precisa de pelo menos {lookback} pontos; recebido {len(close_prices)}.")

    if steps < 1:
        raise ValueError("steps deve ser >= 1")

    window = np.asarray(
        close_prices[-lookback:],
        dtype=np.float32,
    ).reshape(-1, 1)

    if not np.isfinite(window).all():
        raise ValueError(
            "A série contém valores não finitos."
        )

    if np.any(window <= 0):
        raise ValueError(
            "Todos os preços devem ser positivos."
        )
    scaled = scaler.transform(window)
    X = scaled.reshape(1, lookback, 1)

    predictions: list[float] = []
    current_input = X.copy()

    for _ in range(steps):
        pred_scaled = model.predict(current_input, verbose=0)
        pred_value = float(scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0])
        predictions.append(pred_value)

        if steps == 1:
            break
        next_scaled = pred_scaled.reshape(1, 1, 1)
        current_input = np.concatenate([current_input[:, 1:, :], next_scaled], axis=1)

    return predictions
