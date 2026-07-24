from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import AppConfig, load_config
from src.data.preprocess import preprocess
from src.model.train import train


EXPERIMENTS = [
    {
        "name": "exp_01_current",
        "lstm_units": 64,
        "dropout": 0.2,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 50,
        "early_stopping_patience": 8,
    },
    {
        "name": "exp_02_smaller",
        "lstm_units": 32,
        "dropout": 0.1,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 50,
        "early_stopping_patience": 8,
    },
    {
        "name": "exp_03_less_dropout",
        "lstm_units": 64,
        "dropout": 0.1,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 50,
        "early_stopping_patience": 8,
    },
    {
        "name": "exp_04_lower_learning_rate",
        "lstm_units": 64,
        "dropout": 0.2,
        "learning_rate": 0.0005,
        "batch_size": 32,
        "epochs": 50,
        "early_stopping_patience": 8,
    },
    {
        "name": "exp_05_larger_model",
        "lstm_units": 128,
        "dropout": 0.2,
        "learning_rate": 0.0005,
        "batch_size": 32,
        "epochs": 50,
        "early_stopping_patience": 8,
    },
]

REFINEMENT_EXPERIMENTS = [
    {
        "name": "refine_01_extended",
        "lstm_units": 64,
        "dropout": 0.1,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 250,
        "early_stopping_patience": 12,
    },
    {
        "name": "refine_02_no_dropout",
        "lstm_units": 64,
        "dropout": 0.0,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 250,
        "early_stopping_patience": 12,
    },
    {
        "name": "refine_03_batch_16",
        "lstm_units": 64,
        "dropout": 0.1,
        "learning_rate": 0.001,
        "batch_size": 16,
        "epochs": 250,
        "early_stopping_patience": 12,
    },
    {
        "name": "refine_04_no_dropout_extended",
        "lstm_units": 64,
        "dropout": 0.0,
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 250,
        "early_stopping_patience": 20,
    },
]


def load_raw_data(config: AppConfig) -> pd.DataFrame:
    """Carrega o CSV definitivo do experimento."""

    path = (
        config.raw_dir
        / f"{config.symbol}_{config.start_date}_{config.end_date}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"CSV não encontrado: {path}\n"
            "Execute antes o script de validação dos dados."
        )

    return pd.read_csv(
        path,
        index_col=0,
        parse_dates=True,
    )


def load_json(path: Path) -> dict:
    """Carrega um arquivo JSON."""

    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def create_experiment_config(
    base_config: AppConfig,
    experiment: dict,
) -> AppConfig:
    """Cria uma configuração isolada para um experimento."""

    model_config = replace(
    base_config.model,
    lstm_units=experiment["lstm_units"],
    dropout=experiment["dropout"],
    learning_rate=experiment["learning_rate"],
    batch_size=experiment["batch_size"],
    epochs=experiment.get(
        "epochs",
        base_config.model.epochs,
    ),
    early_stopping_patience=experiment.get(
        "early_stopping_patience",
        base_config.model.early_stopping_patience,
    ),
)

    experiment_artifacts = (
        base_config.artifacts_dir
        / "experiments"
        / experiment["name"]
    )

    experiment_reports = (
        base_config.reports_dir
        / "experiments"
        / experiment["name"]
    )

    config = replace(
        base_config,
        model=model_config,
        artifacts_dir=experiment_artifacts,
        reports_dir=experiment_reports,
    )

    config.ensure_dirs()

    return config


def main() -> None:
    args = parse_args()

    experiments = (
        EXPERIMENTS
        if args.suite == "initial"
        else REFINEMENT_EXPERIMENTS
    )

    base_config = load_config()
    dataframe = load_raw_data(base_config)

    baseline_path = (
        base_config.reports_dir
        / "baseline_metrics.json"
    )

    baseline_result = load_json(baseline_path)
    baseline_samples = baseline_result["test_samples"]

    results: list[dict] = []

    print("\nEXPERIMENTOS DE HIPERPARÂMETROS")
    print(f"Ticker:       {base_config.symbol}")
    print(f"Lookback:     {base_config.lookback}")
    print(f"Experimentos: {len(experiments)}")

    for index, experiment in enumerate(experiments, start=1):
        print("\n" + "=" * 70)
        print(
            f"EXPERIMENTO {index}/{len(experiments)}: "
            f"{experiment['name']}"
        )
        print("=" * 70)

        config = create_experiment_config(
            base_config,
            experiment,
        )

        dataset = preprocess(
            dataframe,
            config,
        )

        if len(dataset.X_test) != baseline_samples:
            raise ValueError(
                "O experimento não utiliza a mesma quantidade "
                "de amostras de teste do baseline."
            )

        # Libera recursos deixados pelo modelo anterior.
        tf.keras.backend.clear_session()
        gc.collect()

        model, metrics = train(
            dataset,
            config,
        )

        history_path = (
            config.reports_dir
            / "training_history.json"
        )

        history = load_json(history_path)

        validation_losses = history["val_loss"]

        best_epoch_index = int(
            np.argmin(validation_losses)
        )

        result = {
            "name": experiment["name"],
            "lookback": config.lookback,
            "lstm_units": config.model.lstm_units,
            "dropout": config.model.dropout,
            "learning_rate": config.model.learning_rate,
            "batch_size": config.model.batch_size,
            "epochs_configured": config.model.epochs,
            "epochs_executed": len(history["loss"]),
            "best_epoch": best_epoch_index + 1,
            "min_val_loss": float(
                validation_losses[best_epoch_index]
            ),
            "test_mae": metrics["mae"],
            "test_rmse": metrics["rmse"],
            "test_mape": metrics["mape"],
            "artifacts_dir": str(config.artifacts_dir),
            "reports_dir": str(config.reports_dir),
        }

        results.append(result)

        print("\nRESULTADO DO EXPERIMENTO")
        print(f"Melhor época:       {result['best_epoch']}")
        print(f"Menor val_loss:     {result['min_val_loss']:.8f}")
        print(f"MAE teste:          {result['test_mae']:.4f}")
        print(f"RMSE teste:         {result['test_rmse']:.4f}")
        print(f"MAPE teste:         {result['test_mape']:.4f}%")

        del model
        del dataset

        tf.keras.backend.clear_session()
        gc.collect()

    results_table = pd.DataFrame(results)

    # A escolha é feita pela validação, não pelo teste.
    results_table = results_table.sort_values(
        by="min_val_loss",
        ascending=True,
    ).reset_index(drop=True)

    results_table.insert(
        0,
        "validation_rank",
        np.arange(1, len(results_table) + 1),
    )

    result_name = (
        "experiment_results"
        if args.suite == "initial"
        else "refinement_results"
    )

    csv_path = (
        base_config.reports_dir
        / f"{result_name}.csv"
    )

    json_path = (
        base_config.reports_dir
        / f"{result_name}.json"
    )

    results_table.to_csv(
        csv_path,
        index=False,
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "selection_metric": "min_val_loss",
                "best_experiment": results_table.iloc[0].to_dict(),
                "experiments": results_table.to_dict(
                    orient="records"
                ),
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    columns_to_show = [
        "validation_rank",
        "name",
        "lstm_units",
        "dropout",
        "learning_rate",
        "batch_size",
        "best_epoch",
        "min_val_loss",
        "test_mae",
        "test_rmse",
        "test_mape",
    ]

    print("\n" + "=" * 70)
    print("RESUMO DOS EXPERIMENTOS")
    print("=" * 70)

    print(
        results_table[columns_to_show].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    best = results_table.iloc[0]

    print("\nMELHOR CANDIDATO PELA VALIDAÇÃO")
    print(f"Experimento:    {best['name']}")
    print(f"Unidades LSTM:  {int(best['lstm_units'])}")
    print(f"Dropout:        {best['dropout']}")
    print(f"Learning rate:  {best['learning_rate']}")
    print(f"Batch size:     {int(best['batch_size'])}")
    print(f"Melhor época:   {int(best['best_epoch'])}")
    print(f"Menor val_loss: {best['min_val_loss']:.8f}")

    print("\nArquivos gerados:")
    print(f"  {csv_path}")
    print(f"  {json_path}")

    print("\nEXPERIMENTOS CONCLUÍDOS COM SUCESSO!")

def parse_args() -> argparse.Namespace:
    """Lê o conjunto de experimentos que será executado."""

    parser = argparse.ArgumentParser(
        description="Executa experimentos da LSTM."
    )

    parser.add_argument(
        "--suite",
        choices=["initial", "refinement"],
        default="initial",
        help="Conjunto de experimentos que será executado.",
    )

    return parser.parse_args()

if __name__ == "__main__":
    main()