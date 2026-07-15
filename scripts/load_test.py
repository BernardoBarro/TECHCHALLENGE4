#!/usr/bin/env python

"""Executa um teste de carga simples contra o endpoint /predict."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa um teste de carga simples na API."
    )

    parser.add_argument(
        "base_url",
        nargs="?",
        default="http://127.0.0.1:8000",
        help="URL base da API.",
    )

    parser.add_argument(
        "--requests",
        type=int,
        default=100,
        help="Quantidade total de chamadas ao endpoint /predict.",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Quantidade máxima de chamadas simultâneas.",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Chamadas de aquecimento excluídas das métricas.",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Timeout de cada chamada, em segundos.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/load_test_results.json"),
        help="Arquivo JSON que receberá o resultado.",
    )

    args = parser.parse_args()

    if args.requests < 1:
        parser.error("--requests deve ser maior que zero.")

    if args.concurrency < 1:
        parser.error("--concurrency deve ser maior que zero.")

    if args.concurrency > args.requests:
        parser.error(
            "--concurrency não pode ser maior que --requests."
        )

    if args.warmup < 0:
        parser.error("--warmup não pode ser negativo.")

    if args.timeout <= 0:
        parser.error("--timeout deve ser maior que zero.")

    return args


def percentile(
    values: list[float],
    percentage: float,
) -> float:
    """Calcula um percentil pelo método nearest-rank."""

    if not values:
        raise ValueError(
            "Não é possível calcular percentil sem valores."
        )

    ordered = sorted(values)

    index = math.ceil(
        percentage / 100 * len(ordered)
    ) - 1

    index = max(
        0,
        min(index, len(ordered) - 1),
    )

    return ordered[index]


def send_prediction(
    client: httpx.Client,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Executa uma requisição e registra seu resultado."""

    started_at = time.perf_counter()

    try:
        response = client.post(
            "/predict",
            json=payload,
        )

        duration_ms = (
            time.perf_counter() - started_at
        ) * 1000

        return {
            "success": response.is_success,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
            "error": (
                None
                if response.is_success
                else response.text
            ),
        }

    except Exception as exception:
        duration_ms = (
            time.perf_counter() - started_at
        ) * 1000

        return {
            "success": False,
            "status_code": None,
            "duration_ms": duration_ms,
            "error": str(exception),
        }


def validate_api(
    client: httpx.Client,
) -> tuple[int, dict[str, Any]]:
    """Confirma que a API está pronta e obtém seus metadados."""

    health_response = client.get("/health")
    health_response.raise_for_status()

    ready_response = client.get("/ready")
    ready_response.raise_for_status()

    ready_data = ready_response.json()

    if not ready_data.get("ready"):
        raise RuntimeError(
            "A API respondeu, mas o modelo não está pronto."
        )

    metadata_response = client.get("/metadata")
    metadata_response.raise_for_status()

    metadata = metadata_response.json()
    lookback = metadata.get("lookback")

    if not isinstance(lookback, int) or lookback < 1:
        raise ValueError(
            "A API retornou um lookback inválido."
        )

    return lookback, metadata


def main() -> None:
    args = parse_args()

    base_url = args.base_url.rstrip("/")

    print("\nTESTE DE CARGA SIMPLES")
    print(f"URL:           {base_url}")
    print(f"Requisições:   {args.requests}")
    print(f"Concorrência:  {args.concurrency}")
    print(f"Aquecimento:   {args.warmup}")

    with httpx.Client(
        base_url=base_url,
        timeout=args.timeout,
    ) as client:
        lookback, metadata = validate_api(
            client
        )

        sample_close = [
            95.0 + index * 0.2
            for index in range(lookback)
        ]

        payload = {
            "close": sample_close,
            "steps": 1,
        }

        print(
            f"Lookback obtido da API: {lookback}"
        )

        if args.warmup:
            print(
                f"\nExecutando {args.warmup} "
                "requisições de aquecimento..."
            )

        for _ in range(args.warmup):
            response = client.post(
                "/predict",
                json=payload,
            )

            response.raise_for_status()

        print("\nIniciando carga...")

        started_at = time.perf_counter()

        results: list[dict[str, Any]] = []

        with ThreadPoolExecutor(
            max_workers=args.concurrency
        ) as executor:
            futures = [
                executor.submit(
                    send_prediction,
                    client,
                    payload,
                )
                for _ in range(args.requests)
            ]

            completed = 0

            for future in as_completed(futures):
                results.append(
                    future.result()
                )

                completed += 1

                if (
                    completed % 10 == 0
                    or completed == args.requests
                ):
                    print(
                        f"Concluídas: "
                        f"{completed}/{args.requests}"
                    )

        total_duration_seconds = (
            time.perf_counter() - started_at
        )

    successful_results = [
        result
        for result in results
        if result["success"]
    ]

    failed_results = [
        result
        for result in results
        if not result["success"]
    ]

    successful_durations = [
        result["duration_ms"]
        for result in successful_results
    ]

    status_counts = Counter(
        (
            str(result["status_code"])
            if result["status_code"] is not None
            else "exception"
        )
        for result in results
    )

    success_count = len(successful_results)
    failure_count = len(failed_results)

    error_rate = (
        failure_count / args.requests * 100
    )

    throughput = (
        args.requests / total_duration_seconds
        if total_duration_seconds > 0
        else 0.0
    )

    latency_summary = None

    if successful_durations:
        latency_summary = {
            "minimum": min(
                successful_durations
            ),
            "average": statistics.mean(
                successful_durations
            ),
            "median": statistics.median(
                successful_durations
            ),
            "p95": percentile(
                successful_durations,
                95,
            ),
            "p99": percentile(
                successful_durations,
                99,
            ),
            "maximum": max(
                successful_durations
            ),
        }

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "base_url": base_url,
        "symbol": metadata.get("symbol"),
        "lookback": lookback,
        "configuration": {
            "requests": args.requests,
            "concurrency": args.concurrency,
            "warmup_requests": args.warmup,
            "timeout_seconds": args.timeout,
        },
        "results": {
            "successful_requests": success_count,
            "failed_requests": failure_count,
            "error_rate_percent": error_rate,
            "status_counts": dict(
                status_counts
            ),
            "total_duration_seconds": (
                total_duration_seconds
            ),
            "throughput_requests_per_second": (
                throughput
            ),
            "latency_ms": latency_summary,
        },
        "errors": [
            {
                "status_code": result[
                    "status_code"
                ],
                "error": result["error"],
            }
            for result in failed_results[:10]
        ],
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        args.output,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nRESULTADO")

    print(
        f"Sucessos:       "
        f"{success_count}/{args.requests}"
    )

    print(
        f"Falhas:         "
        f"{failure_count}/{args.requests}"
    )

    print(
        f"Taxa de erro:   "
        f"{error_rate:.2f}%"
    )

    print(
        f"Tempo total:    "
        f"{total_duration_seconds:.2f} s"
    )

    print(
        f"Throughput:     "
        f"{throughput:.2f} req/s"
    )

    if latency_summary:
        print("\nLATÊNCIA")

        print(
            f"Mínima:         "
            f"{latency_summary['minimum']:.2f} ms"
        )

        print(
            f"Média:          "
            f"{latency_summary['average']:.2f} ms"
        )

        print(
            f"Mediana:        "
            f"{latency_summary['median']:.2f} ms"
        )

        print(
            f"P95:            "
            f"{latency_summary['p95']:.2f} ms"
        )

        print(
            f"P99:            "
            f"{latency_summary['p99']:.2f} ms"
        )

        print(
            f"Máxima:         "
            f"{latency_summary['maximum']:.2f} ms"
        )

    print(
        f"\nRelatório salvo em: "
        f"{args.output}"
    )

    if failed_results:
        raise SystemExit(
            "O teste terminou com requisições que falharam."
        )

    print(
        "\nTESTE DE CARGA CONCLUÍDO COM SUCESSO!"
    )


if __name__ == "__main__":
    main()