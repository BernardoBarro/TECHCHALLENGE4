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


def load_artifacts(artifacts_dir: Path) -> ArtifactBundle:
    model_path = artifacts_dir / "model.keras"
    scaler_path = artifacts_dir / "scaler.pkl"
    metadata_path = artifacts_dir / "metadata.json"

    for p in (model_path, scaler_path, metadata_path):
        if not p.exists():
            raise FileNotFoundError(f"Artefato não encontrado: {p}")

    model = keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    return ArtifactBundle(model=model, scaler=scaler, metadata=metadata)
