"""Arquitetura LSTM em Keras."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

from src.config import AppConfig


def build_lstm_model(config: AppConfig) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(config.lookback, 1)),
            keras.layers.LSTM(config.model.lstm_units, return_sequences=False),
            keras.layers.Dropout(config.model.dropout),
            keras.layers.Dense(config.forecast_horizon),
        ],
        name="lstm_stock_predictor",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.model.learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def set_random_seed(seed: int) -> None:
    tf.random.set_seed(seed)
    import numpy as np

    np.random.seed(seed)
