"""Coleta de dados históricos via yfinance."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import AppConfig

logger = logging.getLogger(__name__)


def download_stock_data(
    symbol: str,
    start: str,
    end: str,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Baixa OHLCV e retorna DataFrame com coluna Close."""
    logger.info("Baixando %s de %s até %s", symbol, start, end)
    df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"Nenhum dado retornado para {symbol} no período informado.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    if "Date" not in df.columns and "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "Date"})

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()

    if "Close" not in df.columns:
        raise ValueError("Coluna Close não encontrada no dataset.")

    result = df[["Close"]].copy()
    result = result[~result.index.duplicated(keep="first")]

    logger.info("Linhas obtidas: %d | período: %s → %s", len(result), result.index.min(), result.index.max())

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(save_path)
        logger.info("CSV salvo em %s", save_path)

    return result


def download_from_config(config: AppConfig) -> pd.DataFrame:
    filename = f"{config.symbol}_{config.start_date}_{config.end_date}.csv"
    path = config.raw_dir / filename
    return download_stock_data(config.symbol, config.start_date, config.end_date, save_path=path)
