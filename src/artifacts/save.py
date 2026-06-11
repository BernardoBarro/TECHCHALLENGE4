"""Persistência de modelo, scaler e metadados."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from tensorflow import keras


def save_artifacts(
    model: keras.Model,
    scaler,
    metadata: dict,
    artifacts_dir: Path,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "model.keras"
    scaler_path = artifacts_dir / "scaler.pkl"
    metadata_path = artifacts_dir / "metadata.json"

    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
