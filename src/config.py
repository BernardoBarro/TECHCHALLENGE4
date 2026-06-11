"""Configuração central do projeto."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"


@dataclass
class ModelConfig:
    lstm_units: int = 64
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 50
    early_stopping_patience: int = 8


@dataclass
class AppConfig:
    symbol: str = "DIS"
    start_date: str = "2018-01-01"
    end_date: str = "2024-07-20"
    lookback: int = 60
    forecast_horizon: int = 1
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    raw_dir: Path = field(default_factory=lambda: ROOT_DIR / "data" / "raw")
    processed_dir: Path = field(default_factory=lambda: ROOT_DIR / "data" / "processed")
    artifacts_dir: Path = field(default_factory=lambda: ROOT_DIR / "artifacts")
    reports_dir: Path = field(default_factory=lambda: ROOT_DIR / "reports")

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.processed_dir, self.artifacts_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(path: Path | None = None) -> AppConfig:
    config_path = path or Path(os.getenv("CONFIG_PATH", DEFAULT_CONFIG_PATH))
    if not config_path.exists():
        cfg = AppConfig()
        cfg.ensure_dirs()
        return cfg

    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    model_data = data.pop("model", {})
    paths = data.pop("paths", {})

    cfg = AppConfig(
        symbol=os.getenv("SYMBOL", data.get("symbol", "DIS")),
        start_date=os.getenv("START_DATE", data.get("start_date", "2018-01-01")),
        end_date=os.getenv("END_DATE", data.get("end_date", "2024-07-20")),
        lookback=int(data.get("lookback", 60)),
        forecast_horizon=int(data.get("forecast_horizon", 1)),
        train_ratio=float(data.get("train_ratio", 0.70)),
        val_ratio=float(data.get("val_ratio", 0.15)),
        test_ratio=float(data.get("test_ratio", 0.15)),
        random_seed=int(data.get("random_seed", 42)),
        model=ModelConfig(**model_data) if model_data else ModelConfig(),
        raw_dir=ROOT_DIR / paths.get("raw_dir", "data/raw"),
        processed_dir=ROOT_DIR / paths.get("processed_dir", "data/processed"),
        artifacts_dir=Path(os.getenv("ARTIFACTS_PATH", ROOT_DIR / paths.get("artifacts_dir", "artifacts"))),
        reports_dir=ROOT_DIR / paths.get("reports_dir", "reports"),
    )
    cfg.ensure_dirs()
    return cfg
