from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.model.evaluate import (
    compute_metrics,
    inverse_scale_predictions,
)


def load_json(path: Path) -> dict:
    """Carrega um arquivo JSON e apresenta erro claro caso não exista."""

    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def calculate_improvement(
    baseline_value: float,
    model_value: float,
) -> float:
    """Calcula a melhoria percentual em relação ao baseline.

    Resultado positivo: LSTM melhor.
    Resultado negativo: LSTM pior.
    """

    if baseline_value == 0:
        return 0.0

    return ((baseline_value - model_value) / baseline_value) * 100


def main() -> None:
    config = load_config()

    processed_path = (
        config.processed_dir
        / f"{config.symbol}_processed.npz"
    )

    model_path = config.artifacts_dir / "model.keras"
    scaler_path = config.artifacts_dir / "scaler.pkl"
    pipeline_metrics_path = config.reports_dir / "metrics.json"
    baseline_metrics_path = (
        config.reports_dir
        / "baseline_metrics.json"
    )

    required_paths = [
        processed_path,
        model_path,
        scaler_path,
        pipeline_metrics_path,
        baseline_metrics_path,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Arquivo necessário não encontrado: {path}"
            )

    print(f"Carregando dados processados: {processed_path}")
    processed = np.load(processed_path)

    X_test = processed["X_test"]
    y_test_scaled = processed["y_test"]

    print(f"Carregando modelo: {model_path}")
    model = keras.models.load_model(model_path)

    print(f"Carregando scaler: {scaler_path}")
    scaler = joblib.load(scaler_path)

    print("Gerando previsões da LSTM...")
    y_pred_scaled = model.predict(
        X_test,
        verbose=0,
    )

    # Converte os valores normalizados novamente para preços reais.
    y_true = inverse_scale_predictions(
        y_test_scaled,
        scaler,
    )

    y_pred = inverse_scale_predictions(
        y_pred_scaled,
        scaler,
    )

    lstm_metrics = compute_metrics(
        y_true,
        y_pred,
    )

    pipeline_metrics = load_json(
        pipeline_metrics_path
    )

    baseline_result = load_json(
        baseline_metrics_path
    )

    baseline_metrics = baseline_result["metrics"]

    baseline_samples = baseline_result.get("test_samples")

    if (
        baseline_samples is not None
        and baseline_samples != len(y_true)
    ):
        raise ValueError(
            "Baseline e LSTM foram avaliados com quantidades "
            "diferentes de amostras."
        )

    # Confirma que o recálculo corresponde ao resultado do pipeline.
    for metric_name in ("mae", "rmse", "mape"):
        recalculated = lstm_metrics[metric_name]
        pipeline_value = pipeline_metrics[metric_name]

        if not np.isclose(
            recalculated,
            pipeline_value,
            rtol=1e-5,
            atol=1e-5,
        ):
            raise ValueError(
                f"A métrica {metric_name} recalculada "
                f"({recalculated}) difere do pipeline "
                f"({pipeline_value})."
            )

    differences = {}
    improvements = {}
    winners = {}

    for metric_name in ("mae", "rmse", "mape"):
        baseline_value = baseline_metrics[metric_name]
        lstm_value = lstm_metrics[metric_name]

        differences[metric_name] = (
            lstm_value - baseline_value
        )

        improvements[metric_name] = (
            calculate_improvement(
                baseline_value,
                lstm_value,
            )
        )

        winners[metric_name] = (
            "lstm"
            if lstm_value < baseline_value
            else "baseline"
        )

    comparison = {
        "symbol": config.symbol,
        "test_samples": int(len(y_true)),
        "baseline": baseline_metrics,
        "lstm": lstm_metrics,
        "difference_lstm_minus_baseline": differences,
        "improvement_percent_lstm_vs_baseline": improvements,
        "winner_by_metric": winners,
    }

    predictions = pd.DataFrame(
        {
            "sample": np.arange(
                1,
                len(y_true) + 1,
            ),
            "actual": y_true,
            "predicted": y_pred,
            "error": y_pred - y_true,
            "absolute_error": np.abs(
                y_true - y_pred
            ),
            "percentage_error": (
                np.abs(y_true - y_pred)
                / np.maximum(
                    np.abs(y_true),
                    1e-8,
                )
                * 100
            ),
        }
    )

    config.reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    lstm_metrics_output = (
        config.reports_dir
        / "lstm_metrics.json"
    )

    predictions_output = (
        config.reports_dir
        / "lstm_predictions.csv"
    )

    comparison_json_output = (
        config.reports_dir
        / "model_comparison.json"
    )

    comparison_csv_output = (
        config.reports_dir
        / "model_comparison.csv"
    )

    with open(
        lstm_metrics_output,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            lstm_metrics,
            file,
            indent=2,
            ensure_ascii=False,
        )

    predictions.to_csv(
        predictions_output,
        index=False,
    )

    with open(
        comparison_json_output,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            comparison,
            file,
            indent=2,
            ensure_ascii=False,
        )

    comparison_table = pd.DataFrame(
        [
            {
                "model": "baseline",
                **baseline_metrics,
            },
            {
                "model": "lstm",
                **lstm_metrics,
            },
        ]
    )

    comparison_table.to_csv(
        comparison_csv_output,
        index=False,
    )

    print("\nAVALIAÇÃO DA LSTM")
    print(f"Amostras de teste: {len(y_true)}")
    print(f"MAE:               {lstm_metrics['mae']:.4f}")
    print(f"RMSE:              {lstm_metrics['rmse']:.4f}")
    print(f"MAPE:              {lstm_metrics['mape']:.4f}%")

    print("\nCOMPARAÇÃO COM O BASELINE")
    print(
        comparison_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nMELHORIA DA LSTM EM RELAÇÃO AO BASELINE")

    for metric_name in ("mae", "rmse", "mape"):
        improvement = improvements[metric_name]
        winner = winners[metric_name]

        print(
            f"{metric_name.upper():5}: "
            f"{improvement:+.2f}% "
            f"| melhor: {winner}"
        )

    print("\nPrimeiras previsões:")
    print(
        predictions.head(10).to_string(
            index=False,
        )
    )

    print("\nArquivos gerados:")
    print(f"  {lstm_metrics_output}")
    print(f"  {predictions_output}")
    print(f"  {comparison_json_output}")
    print(f"  {comparison_csv_output}")

    print("\nAVALIAÇÃO CONCLUÍDA COM SUCESSO!")


if __name__ == "__main__":
    main()