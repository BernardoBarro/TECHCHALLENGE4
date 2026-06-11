#!/usr/bin/env python
"""Teste de carga leve na API."""

import json
import sys
import time
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
N = 10


def main() -> None:
    health = httpx.get(f"{BASE}/health", timeout=30)
    health.raise_for_status()

    meta = httpx.get(f"{BASE}/metadata", timeout=30)
    meta.raise_for_status()
    lookback = meta.json().get("lookback", 60)

    sample_close = [100.0 + i * 0.1 for i in range(lookback)]
    payload = {"close": sample_close, "steps": 1}

    durations = []
    for i in range(N):
        t0 = time.perf_counter()
        r = httpx.post(f"{BASE}/predict", json=payload, timeout=60)
        elapsed = (time.perf_counter() - t0) * 1000
        durations.append(elapsed)
        r.raise_for_status()
        print(f"Request {i + 1}: {r.status_code} — {elapsed:.1f} ms")

    print(json.dumps({"avg_ms": sum(durations) / len(durations), "p95_ms": sorted(durations)[int(N * 0.95) - 1]}, indent=2))


if __name__ == "__main__":
    main()
