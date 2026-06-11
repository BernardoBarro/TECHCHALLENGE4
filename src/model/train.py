"""Treinamento do modelo LSTM."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.artifacts.save import save_artifacts
from src.config import AppConfig
from src.data.preprocess import ProcessedDataset
from src.model.evaluate import evaluate_model, save_metrics
from src.model.lstm import build_lstm_model, set_random_seed

logger = logging.getLogger(__name__)


def train(
    dataset: ProcessedDataset,
    config: AppConfig,
) -> tuple[tf.keras.Model, dict]:
    set_random_seed(config.random_seed)

    model = build_lstm_model(config)
    checkpoint_path = config.artifacts_dir / "best_model.keras"

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=config.model.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]

    history = model.fit(
        dataset.X_train,
        dataset.y_train,
        validation_data=(dataset.X_val, dataset.y_val),
        epochs=config.model.epochs,
        batch_size=config.model.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    if checkpoint_path.exists():
        model = tf.keras.models.load_model(checkpoint_path)

    metrics = evaluate_model(model, dataset.X_test, dataset.y_test, dataset.scaler)
    logger.info("Métricas teste: %s", metrics)

    save_metrics(metrics, config.reports_dir / "metrics.json")

    history_path = config.reports_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    _save_loss_plot(history, config.reports_dir / "loss_curve.png")

    metadata = {
        "model_version": "1.0.0",
        "symbol": config.symbol,
        "start_date": config.start_date,
        "end_date": config.end_date,
        "lookback": config.lookback,
        "forecast_horizon": config.forecast_horizon,
        "features": dataset.feature_names,
        "scaler_type": "MinMaxScaler",
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "framework": tf.__version__,
        "random_seed": config.random_seed,
        "hyperparameters": {
            "lstm_units": config.model.lstm_units,
            "dropout": config.model.dropout,
            "learning_rate": config.model.learning_rate,
            "batch_size": config.model.batch_size,
            "epochs": config.model.epochs,
        },
        "data_metadata": dataset.metadata,
    }

    save_artifacts(model, dataset.scaler, metadata, config.artifacts_dir)
    return model, metrics


def _save_loss_plot(history, path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(history.history.get("loss", []), label="train")
    plt.plot(history.history.get("val_loss", []), label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training Loss")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()
