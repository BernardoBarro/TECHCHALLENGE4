from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.download import download_from_config
from src.data.preprocess import preprocess, save_processed


def validate_raw_data(df: pd.DataFrame, end_date: str) -> None:
    """Valida os dados obtidos do Yahoo Finance."""

    if df.empty:
        raise ValueError("O dataset está vazio.")

    if "Close" not in df.columns:
        raise ValueError("A coluna Close não foi encontrada.")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("O índice do dataset não contém datas.")

    if not df.index.is_monotonic_increasing:
        raise ValueError("As datas não estão em ordem cronológica.")

    if df.index.has_duplicates:
        raise ValueError("Existem datas duplicadas no dataset.")

    close = df["Close"]

    if close.isna().any():
        raise ValueError(
            f"Foram encontrados {int(close.isna().sum())} valores ausentes."
        )

    if not np.isfinite(close.to_numpy()).all():
        raise ValueError("Existem valores infinitos ou inválidos.")

    if (close <= 0).any():
        raise ValueError("Existem preços menores ou iguais a zero.")

    configured_end = pd.Timestamp(end_date)

    if df.index.max() >= configured_end:
        raise ValueError(
            "Foi encontrado um registro igual ou posterior à data final."
        )


def validate_processed_data(dataset, config, raw_rows: int) -> None:
    """Valida os arrays preparados para a LSTM."""

    arrays = {
        "X_train": dataset.X_train,
        "y_train": dataset.y_train,
        "X_val": dataset.X_val,
        "y_val": dataset.y_val,
        "X_test": dataset.X_test,
        "y_test": dataset.y_test,
    }

    for name, array in arrays.items():
        if len(array) == 0:
            raise ValueError(f"{name} está vazio.")

        if np.isnan(array).any():
            raise ValueError(f"{name} contém NaN.")

        if not np.isfinite(array).all():
            raise ValueError(f"{name} contém valores infinitos.")

    if dataset.X_train.ndim != 3:
        raise ValueError("X_train deveria possuir três dimensões.")

    if dataset.X_train.shape[1] != config.lookback:
        raise ValueError(
            "A quantidade de passos da janela não corresponde ao lookback."
        )

    if dataset.X_train.shape[2] != 1:
        raise ValueError("O modelo deveria receber uma única feature.")

    if dataset.y_train.shape[1] != config.forecast_horizon:
        raise ValueError(
            "O formato da saída não corresponde ao forecast_horizon."
        )

    expected_sequences = (
        raw_rows
        - config.lookback
        - config.forecast_horizon
        + 1
    )

    actual_sequences = (
        len(dataset.X_train)
        + len(dataset.X_val)
        + len(dataset.X_test)
    )

    if actual_sequences != expected_sequences:
        raise ValueError(
            "Quantidade incorreta de sequências: "
            f"esperado={expected_sequences}, obtido={actual_sequences}."
        )

    train_ratio = len(dataset.X_train) / actual_sequences
    val_ratio = len(dataset.X_val) / actual_sequences
    test_ratio = len(dataset.X_test) / actual_sequences

    print("\nDivisão efetiva das sequências:")
    print(f"  Treino:     {train_ratio:.2%}")
    print(f"  Validação:  {val_ratio:.2%}")
    print(f"  Teste:      {test_ratio:.2%}")


def main() -> None:
    config = load_config()

    print("Configuração:")
    print(f"  Ticker:     {config.symbol}")
    print(f"  Período:    {config.start_date} até {config.end_date}")
    print(f"  Lookback:   {config.lookback}")
    print(f"  Horizonte:  {config.forecast_horizon}")

    df = download_from_config(config)

    validate_raw_data(df, config.end_date)

    print("\nDados coletados:")
    print(f"  Registros:        {len(df)}")
    print(f"  Primeira data:    {df.index.min().date()}")
    print(f"  Última data:      {df.index.max().date()}")
    print(f"  Valores ausentes: {int(df['Close'].isna().sum())}")
    print(f"  Datas duplicadas: {int(df.index.duplicated().sum())}")
    print(f"  Menor fechamento: {df['Close'].min():.2f}")
    print(f"  Maior fechamento: {df['Close'].max():.2f}")
    print(f"  Média:             {df['Close'].mean():.2f}")

    dataset = preprocess(df, config)
    validate_processed_data(dataset, config, len(df))

    processed_path = save_processed(dataset, config)

    print("\nFormatos gerados:")
    print(f"  X_train: {dataset.X_train.shape}")
    print(f"  y_train: {dataset.y_train.shape}")
    print(f"  X_val:   {dataset.X_val.shape}")
    print(f"  y_val:   {dataset.y_val.shape}")
    print(f"  X_test:  {dataset.X_test.shape}")
    print(f"  y_test:  {dataset.y_test.shape}")

    print("\nScaler:")
    print(f"  Menor valor do treino: {dataset.scaler.data_min_[0]:.2f}")
    print(f"  Maior valor do treino: {dataset.scaler.data_max_[0]:.2f}")

    print(f"\nDados processados salvos em: {processed_path}")
    print("\nVALIDAÇÃO CONCLUÍDA COM SUCESSO!")


if __name__ == "__main__":
    main()