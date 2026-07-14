"""Schemas Pydantic da API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import math

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"


class ReadyResponse(BaseModel):
    ready: bool
    model_loaded: bool
    symbol: str | None = None


class PredictRequest(BaseModel):
    close: list[float] = Field(..., min_length=1)
    steps: int = Field(default=1, ge=1, le=30)

    @field_validator("close")
    @classmethod
    def validate_positive(cls, v: list[float]) -> list[float]:
        if any(p <= 0 for p in v):
            raise ValueError("Todos os preços close devem ser positivos.")
        if len(v) > 10000:
            raise ValueError("Máximo de 10000 pontos por requisição.")
        return v
    
    @field_validator("close")
    @classmethod
    def validate_close(
        cls,
        values: list[float],
    ) -> list[float]:
        if any(
            not math.isfinite(price)
            for price in values
        ):
            raise ValueError(
                "Os preços close devem ser números finitos."
            )

        if any(
            price <= 0
            for price in values
        ):
            raise ValueError(
                "Todos os preços close devem ser positivos."
            )

        if len(values) > 10000:
            raise ValueError(
                "Máximo de 10000 pontos por requisição."
            )

        return values


class PredictResponse(BaseModel):
    symbol: str
    predictions: list[float]
    horizon: int
    lookback_used: int
    currency: str = "USD"
    generated_at: str


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ModelMetadataResponse(BaseModel):
    model_version: str | None = None
    symbol: str | None = None
    lookback: int | None = None
    forecast_horizon: int | None = None
    metrics: dict[str, Any] | None = None
