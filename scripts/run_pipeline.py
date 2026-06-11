#!/usr/bin/env python
"""Pipeline completa: download → preprocess → train."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.download import download_from_config
from src.data.preprocess import preprocess, save_processed
from src.model.train import train

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline LSTM Tech Challenge")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    logger.info("Símbolo: %s | %s → %s", config.symbol, config.start_date, config.end_date)

    if args.skip_download:
        import pandas as pd

        csv_path = config.raw_dir / f"{config.symbol}_{config.start_date}_{config.end_date}.csv"
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    else:
        df = download_from_config(config)

    dataset = preprocess(df, config)
    save_processed(dataset, config)
    model, metrics = train(dataset, config)

    logger.info("Pipeline concluída. Métricas: %s", metrics)
    logger.info("Artefatos em: %s", config.artifacts_dir)


if __name__ == "__main__":
    main()
