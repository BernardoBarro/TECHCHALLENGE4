"""API FastAPI para inferência do modelo LSTM."""

from __future__ import annotations

import base64
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib import request

import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest

from src.api.inference import inference_service
from src.api.middleware import INFERENCE_DURATION, MetricsMiddleware
from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelMetadataResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    utc_now_iso,
)
from src.config import load_config

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

MEMORY_GAUGE = Gauge(
    "app_process_resident_memory_bytes",
    "Memória RSS do processo da API",
)

# Ícone mínimo para evitar 404 quando o navegador abre /docs
_FAVICON_ICO = base64.b64decode(
    "AAABAAEAAQEAAAEAGAAwAAAAFgAAACgAAAABAAAAAgAAAAEAGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAP///wAA"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    artifacts_path = Path(os.getenv("ARTIFACTS_PATH", cfg.artifacts_dir))
    try:
        inference_service.load(artifacts_path)
        logger.info("Artefatos carregados de %s", artifacts_path)
    except FileNotFoundError as e:
        logger.warning("Modelo não encontrado no startup: %s", e)
    yield


app = FastAPI(
    title="Tech Challenge — LSTM Stock Prediction API",
    description="API REST para previsão de preço de fechamento (Fase 04 — FIAP)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(MetricsMiddleware)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(content=_FAVICON_ICO, media_type="image/x-icon")


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse()


@app.get("/ready", response_model=ReadyResponse)
async def ready():
    if not inference_service.loaded:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    return ReadyResponse(
        ready=True,
        model_loaded=True,
        symbol=inference_service.metadata.get("symbol"),
    )


@app.get("/metadata", response_model=ModelMetadataResponse)
async def metadata():
    if not inference_service.loaded:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    m = inference_service.metadata
    return ModelMetadataResponse(
        model_version=m.get("model_version"),
        symbol=m.get("symbol"),
        lookback=m.get("lookback"),
        forecast_horizon=m.get("forecast_horizon"),
        metrics=m.get("metrics"),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(body: PredictRequest, request: Request):
    if not inference_service.loaded:
        raise _error(503, "Modelo não carregado", request)

    lookback = inference_service.lookback
    if len(body.close) < lookback:
        raise _error(
            400,
            f"Janela insuficiente: envie pelo menos {lookback} valores em 'close'.",
            request,
        )

    horizon = int(
        inference_service.metadata.get(
            "forecast_horizon",
            1,
        )
    )

    if body.steps > horizon:
        raise _error(
            400,
            (
                f"O modelo suporta no máximo {horizon} "
                "passo(s) de previsão."
            ),
            request,
        )

    steps = body.steps

    try:
        predictions = inference_service.predict(body.close, steps=steps)
    except ValueError as e:
        raise _error(400, str(e), request) from e
    except Exception as e:
        logger.exception("Erro na inferência")
        raise _error(500, "Falha interna na inferência", request) from e

    request.state.inference_ms = inference_service.last_inference_ms
    INFERENCE_DURATION.observe(inference_service.last_inference_ms / 1000)

    return PredictResponse(
        symbol=inference_service.metadata.get("symbol", "UNKNOWN"),
        predictions=predictions,
        horizon=steps,
        lookback_used=lookback,
        generated_at=utc_now_iso(),
    )


@app.get("/metrics")
async def metrics():
    MEMORY_GAUGE.set(psutil.Process().memory_info().rss)
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _error(status: int, message: str, request: Request) -> HTTPException:
    rid = getattr(request.state, "request_id", None)
    detail = message if not rid else f"{message} (request_id={rid})"
    return HTTPException(status_code=status, detail=detail)


def run() -> None:
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    run()
