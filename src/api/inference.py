"""Serviço de inferência online."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from src.artifacts.load import ArtifactBundle, load_artifacts
from src.artifacts.predict import predict_close

logger = logging.getLogger(__name__)


class InferenceService:
    def __init__(self) -> None:
        self._bundle: ArtifactBundle | None = None
        self._last_inference_ms: float = 0.0

    @property
    def loaded(self) -> bool:
        return self._bundle is not None

    @property
    def last_inference_ms(self) -> float:
        return self._last_inference_ms

    def load(self, artifacts_path: Path) -> None:
        self._bundle = load_artifacts(artifacts_path)
        logger.info("Modelo carregado para %s", self._bundle.metadata.get("symbol"))

    @property
    def metadata(self) -> dict:
        if not self._bundle:
            return {}
        return self._bundle.metadata

    @property
    def lookback(self) -> int:
        return int(self.metadata.get("lookback", 60))

    def predict(self, close: list[float], steps: int = 1) -> list[float]:
        if not self._bundle:
            raise RuntimeError("Modelo não carregado.")

        start = time.perf_counter()
        result = predict_close(
            close,
            self._bundle.model,
            self._bundle.scaler,
            self.lookback,
            steps=steps,
        )
        self._last_inference_ms = (time.perf_counter() - start) * 1000
        return result


inference_service = InferenceService()
