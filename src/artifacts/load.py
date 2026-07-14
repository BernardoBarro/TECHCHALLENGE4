"""Carregamento de artefatos para inferência."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
from tensorflow import keras


@dataclass
class ArtifactBundle:
    model: keras.Model
    scaler: object
    metadata: dict


def load_artifacts(
    artifacts_dir: Path,
) -> ArtifactBundle:
    model_path = artifacts_dir / "model.keras"
    scaler_path = artifacts_dir / "scaler.pkl"
    metadata_path = artifacts_dir / "metadata.json"

    for path in (
        model_path,
        scaler_path,
        metadata_path,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Artefato não encontrado: {path}"
            )

    model = keras.models.load_model(
        model_path,
        compile=False,
    )

    scaler = joblib.load(
        scaler_path
    )

    with open(
        metadata_path,
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    # Valida o lookback informado nos metadados.
    lookback = metadata.get("lookback")

    if (
        not isinstance(lookback, int)
        or lookback < 1
    ):
        raise ValueError(
            "O metadata.json possui lookback inválido."
        )

    # Confirma que o formato esperado pelo modelo
    # corresponde ao lookback dos metadados.
    input_shape = model.input_shape

    if (
        not isinstance(input_shape, tuple)
        or len(input_shape) != 3
        or input_shape[1] != lookback
        or input_shape[2] != 1
    ):
        raise ValueError(
            "O formato de entrada do modelo não corresponde "
            "aos metadados."
        )

    # Confirma que o objeto carregado realmente
    # possui os métodos necessários de um scaler.
    for method_name in (
        "transform",
        "inverse_transform",
    ):
        if not hasattr(
            scaler,
            method_name,
        ):
            raise ValueError(
                f"O scaler não possui o método "
                f"{method_name}()."
            )

    return ArtifactBundle(
        model=model,
        scaler=scaler,
        metadata=metadata,
    )