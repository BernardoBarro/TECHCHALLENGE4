from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import AppConfig, load_config
from src.data.download import download_from_config
from src.data.preprocess import preprocess
from src.model.evaluate import (
    compute_metrics,
    inverse_scale_predictions,
)


def load_data(config: AppConfig) -> pd.DataFrame:
    """Carrega o CSV existente ou baixa os dados caso necessário."""

    raw_path = (
        config.raw_dir
        / f"{config.symbol}_{config.start_date}_{config.end_date}.csv"
    )

    if raw_path.exists():
        print(f"Carregando dados existentes: {raw_path}")

        return pd.read_csv(
            raw_path,
            index_col=0,
            parse_dates=True,
        )

    print("CSV não encontrado. Baixando dados do Yahoo Finance...")

    return download_from_config(config)


def main() -> None:
    config = load_config()

    if config.forecast_horizon != 1:
        raise ValueError(
            "Este baseline foi criado para forecast_horizon igual a 1."
        )

    df = load_data(config)
    dataset = preprocess(df, config)

    # Valor real do próximo pregão.
    y_true_scaled = dataset.y_test[:, 0]

    # Baseline: último fechamento presente em cada janela de teste.
    y_pred_scaled = dataset.X_test[:, -1, 0]

    # Retorna os valores normalizados para os preços originais.
    y_true = inverse_scale_predictions(
        y_true_scaled,
        dataset.scaler,
    )

    y_pred = inverse_scale_predictions(
        y_pred_scaled,
        dataset.scaler,
    )

    metrics = compute_metrics(y_true, y_pred)

    result = {
        "strategy": "persistence",
        "description": (
            "O próximo fechamento é previsto como igual ao último "
            "fechamento conhecido."
        ),
        "symbol": config.symbol,
        "lookback": config.lookback,
        "forecast_horizon": config.forecast_horizon,
        "test_samples": int(len(y_true)),
        "metrics": metrics,
    }

    config.reports_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = config.reports_dir / "baseline_metrics.json"
    predictions_path = config.reports_dir / "baseline_predictions.csv"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )

    predictions = pd.DataFrame(
        {
            "sample": np.arange(1, len(y_true) + 1),
            "actual": y_true,
            "predicted": y_pred,
            "absolute_error": np.abs(y_true - y_pred),
        }
    )

    predictions.to_csv(
        predictions_path,
        index=False,
    )

    print("\nMODELO BASELINE")
    print(f"Ticker:             {config.symbol}")
    print("Estratégia:         próximo preço = último preço")
    print(f"Amostras de teste:  {len(y_true)}")

    print("\nMÉTRICAS")
    print(f"MAE:                {metrics['mae']:.4f}")
    print(f"RMSE:               {metrics['rmse']:.4f}")
    print(f"MAPE:               {metrics['mape']:.4f}%")

    print("\nEXEMPLOS")
    print(predictions.head(10).to_string(index=False))

    print("\nArquivos gerados:")
    print(f"  {metrics_path}")
    print(f"  {predictions_path}")

    print("\nBASELINE CONCLUÍDO COM SUCESSO!")


if __name__ == "__main__":
    main()