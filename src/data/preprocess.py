"""Pré-processamento e janelas temporais para LSTM."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class ProcessedDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler
    feature_names: list[str]
    metadata: dict
    close_series: np.ndarray


def _clean_close(df: pd.DataFrame) -> pd.Series:
    close = df["Close"].astype(float).copy()
    nan_before = close.isna().sum()
    close = close.ffill(limit=5)
    close = close.dropna()
    nan_dropped = nan_before + (df["Close"].shape[0] - len(close))
    logger.info("NaN tratados/removidos: %d", nan_dropped)
    return close


def _create_sequences(
    scaled: np.ndarray,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(lookback, len(scaled) - horizon + 1):
        X.append(scaled[i - lookback : i])
        y.append(scaled[i : i + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _temporal_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float,
    val_ratio: float,
) -> tuple[np.ndarray, ...]:
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return (
        X[:train_end],
        y[:train_end],
        X[train_end:val_end],
        y[train_end:val_end],
        X[val_end:],
        y[val_end:],
    )


def preprocess(df: pd.DataFrame, config: AppConfig) -> ProcessedDataset:
    close = _clean_close(df)
    close_values = close.values.reshape(-1, 1)

    n = len(close_values)
    train_end = int(n * config.train_ratio)
    train_values = close_values[:train_end]

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_values)

    scaled = scaler.transform(close_values).astype(np.float32)
    X, y = _create_sequences(scaled, config.lookback, config.forecast_horizon)

    if len(X) < 100:
        raise ValueError(f"Poucas sequências geradas ({len(X)}). Verifique período ou lookback.")

    X = X.reshape(X.shape[0], X.shape[1], 1)
    y = y.reshape(y.shape[0], config.forecast_horizon)

    X_train, y_train, X_val, y_val, X_test, y_test = _temporal_split(
        X, y, config.train_ratio, config.val_ratio
    )

    metadata = {
        "symbol": config.symbol,
        "lookback": config.lookback,
        "forecast_horizon": config.forecast_horizon,
        "n_samples_total": int(len(X)),
        "shapes": {
            "X_train": list(X_train.shape),
            "X_val": list(X_val.shape),
            "X_test": list(X_test.shape),
        },
        "period_start": str(close.index.min().date()),
        "period_end": str(close.index.max().date()),
        "train_rows": train_end,
    }

    logger.info("Shapes — train: %s, val: %s, test: %s", X_train.shape, X_val.shape, X_test.shape)

    return ProcessedDataset(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        feature_names=["close"],
        metadata=metadata,
        close_series=close_values.flatten(),
    )


def save_processed(dataset: ProcessedDataset, config: AppConfig) -> Path:
    out = config.processed_dir / f"{config.symbol}_processed.npz"
    np.savez(
        out,
        X_train=dataset.X_train,
        y_train=dataset.y_train,
        X_val=dataset.X_val,
        y_val=dataset.y_val,
        X_test=dataset.X_test,
        y_test=dataset.y_test,
        close_series=dataset.close_series,
    )
    meta_path = config.processed_dir / f"{config.symbol}_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(dataset.metadata, f, indent=2)
    return out
