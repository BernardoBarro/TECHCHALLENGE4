from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config


REQUIRED_COLUMNS = {
    "sample",
    "actual",
    "predicted",
}


def load_predictions(path: Path) -> pd.DataFrame:
    """Carrega e valida um arquivo de previsões."""

    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo de previsões não encontrado: {path}"
        )

    dataframe = pd.read_csv(path)

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"O arquivo {path.name} não possui as colunas: "
            f"{sorted(missing_columns)}"
        )

    if dataframe.empty:
        raise ValueError(
            f"O arquivo {path.name} está vazio."
        )

    if dataframe[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(
            f"O arquivo {path.name} contém valores ausentes."
        )

    dataframe = dataframe.sort_values(
        "sample"
    ).reset_index(drop=True)

    return dataframe


def save_lstm_chart(
    predictions: pd.DataFrame,
    symbol: str,
    output_path: Path,
) -> None:
    """Gera o gráfico dos valores reais e previstos pela LSTM."""

    plt.figure(figsize=(14, 6))

    plt.plot(
        predictions["sample"],
        predictions["actual"],
        label="Valor real",
        linewidth=1.5,
    )

    plt.plot(
        predictions["sample"],
        predictions["predicted"],
        label="Previsão LSTM",
        linewidth=1.2,
        alpha=0.85,
    )

    plt.title(
        f"Valores reais × previsões da LSTM — {symbol}"
    )
    plt.xlabel(
        "Amostra cronológica do conjunto de teste"
    )
    plt.ylabel(
        "Preço de fechamento ajustado"
    )
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()


def save_models_comparison_chart(
    lstm_predictions: pd.DataFrame,
    baseline_predictions: pd.DataFrame,
    symbol: str,
    output_path: Path,
) -> None:
    """Compara as previsões da LSTM com o baseline."""

    plt.figure(figsize=(14, 6))

    plt.plot(
        lstm_predictions["sample"],
        lstm_predictions["actual"],
        label="Valor real",
        linewidth=1.5,
    )

    plt.plot(
        lstm_predictions["sample"],
        lstm_predictions["predicted"],
        label="Previsão LSTM",
        linewidth=1.1,
        alpha=0.8,
    )

    plt.plot(
        baseline_predictions["sample"],
        baseline_predictions["predicted"],
        label="Previsão baseline",
        linewidth=1.1,
        alpha=0.8,
    )

    plt.title(
        f"Comparação das previsões — {symbol}"
    )
    plt.xlabel(
        "Amostra cronológica do conjunto de teste"
    )
    plt.ylabel(
        "Preço de fechamento ajustado"
    )
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()


def main() -> None:
    config = load_config()

    lstm_path = (
        config.reports_dir
        / "lstm_predictions.csv"
    )

    baseline_path = (
        config.reports_dir
        / "baseline_predictions.csv"
    )

    lstm_predictions = load_predictions(
        lstm_path
    )

    baseline_predictions = load_predictions(
        baseline_path
    )

    if len(lstm_predictions) != len(
        baseline_predictions
    ):
        raise ValueError(
            "LSTM e baseline possuem quantidades "
            "diferentes de previsões."
        )

    if not np.allclose(
        lstm_predictions["actual"],
        baseline_predictions["actual"],
        rtol=1e-5,
        atol=1e-5,
    ):
        raise ValueError(
            "LSTM e baseline não foram avaliados "
            "sobre os mesmos valores reais."
        )

    config.reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    lstm_output = (
        config.reports_dir
        / "lstm_real_vs_predicted.png"
    )

    comparison_output = (
        config.reports_dir
        / "models_real_vs_predicted.png"
    )

    save_lstm_chart(
        predictions=lstm_predictions,
        symbol=config.symbol,
        output_path=lstm_output,
    )

    save_models_comparison_chart(
        lstm_predictions=lstm_predictions,
        baseline_predictions=baseline_predictions,
        symbol=config.symbol,
        output_path=comparison_output,
    )

    print("\nGRÁFICOS DE PREVISÃO")

    print(
        f"Amostras analisadas: "
        f"{len(lstm_predictions)}"
    )

    print("\nArquivos gerados:")
    print(f"  {lstm_output}")
    print(f"  {comparison_output}")

    print(
        "\nGRÁFICOS GERADOS COM SUCESSO!"
    )


if __name__ == "__main__":
    main()