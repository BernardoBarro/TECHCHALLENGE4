"""Middleware de logs e métricas Prometheus."""

from __future__ import annotations

import json
import logging
import time
import uuid

from prometheus_client import Counter, Histogram
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from datetime import datetime, timezone

logger = logging.getLogger("api.access")

REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "Duração das requisições HTTP",
    ["method", "path", "status"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total de requisições HTTP",
    ["method", "path", "status"],
)

INFERENCE_DURATION = Histogram(
    "predict_inference_duration_seconds",
    "Duração da inferência em /predict",
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0),
)


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()

        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        path = request.url.path
        status_code = response.status_code
        status = str(status_code)

        REQUEST_DURATION.labels(
            request.method,
            path,
            status,
        ).observe(duration_ms / 1000)

        REQUEST_COUNT.labels(
            request.method,
            path,
            status,
        ).inc()

        inference_ms = getattr(
            request.state,
            "inference_ms",
            None,
        )

        if status_code >= 500:
            level = "ERROR"
            log_method = logger.error
        elif status_code >= 400:
            level = "WARNING"
            log_method = logger.warning
        else:
            level = "INFO"
            log_method = logger.info

        log_entry = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "level": level,
            "request_id": request_id,
            "path": path,
            "method": request.method,
            "status": status_code,
            "duration_ms": round(
                duration_ms,
                2,
            ),
            "inference_ms": (
                round(inference_ms, 2)
                if inference_ms is not None
                else None
            ),
        }

        log_method(
            json.dumps(
                log_entry,
                ensure_ascii=False,
            )
        )

        response.headers["X-Request-ID"] = request_id
        return response
