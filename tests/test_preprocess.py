"""Testes de pré-processamento de dados."""

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.data.preprocess import preprocess


def _synthetic_df(n: int = 500) -> pd.DataFrame:
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    close = np.linspace(80, 120, n) + np.random.default_rng(42).normal(0, 0.5, n)
    return pd.DataFrame({"Close": close}, index=dates)


def test_preprocess_shapes_and_no_nan():
    config = AppConfig(lookback=30, forecast_horizon=1, random_seed=42)
    df = _synthetic_df(400)
    dataset = preprocess(df, config)

    assert dataset.X_train.shape[1] == 30
    assert dataset.X_train.shape[2] == 1
    assert not np.isnan(dataset.X_train).any()
    assert not np.isnan(dataset.y_test).any()


def test_temporal_split_order():
    config = AppConfig(lookback=20, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    df = _synthetic_df(300)
    dataset = preprocess(df, config)

    assert len(dataset.X_train) > len(dataset.X_val) > 0
    assert len(dataset.X_test) > 0
    total = len(dataset.X_train) + len(dataset.X_val) + len(dataset.X_test)
    assert total > 0
