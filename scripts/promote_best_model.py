from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config


ARTIFACT_FILES = [
    "model.keras",
    "best_model.keras",
    "scaler.pkl",
    "metadata.json",
]

REPORT_FILES = [
    "metrics.json",
    "training_history.json",
    "loss_curve.png",
]


def load_json(path: Path) -> dict:
    """Carrega um arquivo JSON."""

    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def copy_files(
    source_dir: Path,
    destination_dir: Path,
    filenames: list[str],
) -> None:
    """Copia uma lista de arquivos entre diretórios."""

    destination_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename in filenames:
        source = source_dir / filename
        destination = destination_dir / filename

        if not source.exists():
            raise FileNotFoundError(
                f"Arquivo do experimento não encontrado: {source}"
            )

        shutil.copy2(
            source,
            destination,
        )

        print(
            f"Copiado: {source} -> {destination}"
        )

def parse_args() -> argparse.Namespace:
    """Lê o arquivo com os resultados dos experimentos."""

    parser = argparse.ArgumentParser(
        description="Promove o melhor experimento para o modelo final."
    )

    parser.add_argument(
        "--results-file",
        default="experiment_results.json",
        help=(
            "Nome do arquivo JSON localizado dentro "
            "da pasta de relatórios."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()

    experiments_result_path = (
        config.reports_dir
        / args.results_file
    )

    print(
        f"Arquivo de resultados utilizado: "
        f"{experiments_result_path}"
    )

    experiments_result = load_json(
        experiments_result_path
    )

    best_experiment = experiments_result[
        "best_experiment"
    ]

    experiment_name = best_experiment["name"]

    source_artifacts = (
        config.artifacts_dir
        / "experiments"
        / experiment_name
    )

    source_reports = (
        config.reports_dir
        / "experiments"
        / experiment_name
    )

    print("\nPROMOÇÃO DO MELHOR MODELO")
    print(f"Experimento:      {experiment_name}")
    print(
        f"Métrica usada:    "
        f"{experiments_result['selection_metric']}"
    )
    print(
        f"Menor val_loss:   "
        f"{best_experiment['min_val_loss']:.8f}"
    )

    print("\nCopiando artefatos...")

    copy_files(
        source_dir=source_artifacts,
        destination_dir=config.artifacts_dir,
        filenames=ARTIFACT_FILES,
    )

    print("\nCopiando relatórios do treinamento vencedor...")

    copy_files(
        source_dir=source_reports,
        destination_dir=config.reports_dir,
        filenames=REPORT_FILES,
    )

    metadata_path = (
        config.artifacts_dir
        / "metadata.json"
    )

    metadata = load_json(metadata_path)

    metadata["model_selection"] = {
        "experiment": experiment_name,
        "selection_metric": experiments_result[
            "selection_metric"
        ],
        "min_val_loss": best_experiment[
            "min_val_loss"
        ],
        "validation_rank": best_experiment[
            "validation_rank"
        ],
        "best_epoch": best_experiment[
            "best_epoch"
        ],
        "epochs_configured": best_experiment[
            "epochs_configured"
        ],
        "epochs_executed": best_experiment[
            "epochs_executed"
        ],
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    selected_hyperparameters = {
        "lstm_units": best_experiment["lstm_units"],
        "dropout": best_experiment["dropout"],
        "learning_rate": best_experiment[
            "learning_rate"
        ],
        "batch_size": best_experiment["batch_size"],
    }

    for name, expected_value in (
        selected_hyperparameters.items()
    ):
        metadata_value = metadata[
            "hyperparameters"
        ][name]

        if metadata_value != expected_value:
            raise ValueError(
                f"O metadado {name} possui valor "
                f"{metadata_value}, mas o experimento vencedor "
                f"possui {expected_value}."
            )

    print("\nMODELO FINAL PROMOVIDO COM SUCESSO!")
    print(f"Modelo:    {config.artifacts_dir / 'model.keras'}")
    print(f"Scaler:    {config.artifacts_dir / 'scaler.pkl'}")
    print(f"Metadados: {metadata_path}")

    print("\nHiperparâmetros finais:")
    print(
        f"  Unidades LSTM: "
        f"{metadata['hyperparameters']['lstm_units']}"
    )
    print(
        f"  Dropout: "
        f"{metadata['hyperparameters']['dropout']}"
    )
    print(
        f"  Learning rate: "
        f"{metadata['hyperparameters']['learning_rate']}"
    )
    print(
        f"  Batch size: "
        f"{metadata['hyperparameters']['batch_size']}"
    )

    print("\nMétricas finais:")
    print(f"  MAE:  {metadata['metrics']['mae']:.4f}")
    print(f"  RMSE: {metadata['metrics']['rmse']:.4f}")
    print(f"  MAPE: {metadata['metrics']['mape']:.4f}%")


if __name__ == "__main__":
    main()