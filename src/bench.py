"""Reproducible concurrency benchmark for AsyncLlmGuardClient hedging and rate limiting."""

from __future__ import annotations

import asyncio
import json
import statistics
import time

from .async_guard import AsyncLlmGuardClient, BackendConfig, DualRateLimiter, RetryPolicy


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


async def _run_suite(hedged: bool, total_calls: int = 600, concurrency: int = 40) -> dict:
    # Deterministic 20% primary tail stalls (55ms) vs fast 2ms baseline.
    call_counter = 0

    async def mock_transport(backend: BackendConfig, payload: dict) -> dict:
        nonlocal call_counter
        idx = call_counter
        call_counter += 1
        if backend.name == "primary" and (idx % 5 == 0):
            await asyncio.sleep(0.055)
        else:
            await asyncio.sleep(0.002)
        return {
            "id": f"cmp-{idx}",
            "backend": backend.name,
            "usage": {"total_tokens": 120},
        }

    limiter = DualRateLimiter(rpm=600_000, tpm=120_000_000, rpm_burst=1_000, tpm_burst=1_000_000)
    backends = [
        BackendConfig(name="primary", url="http://127.0.0.1:0/v1", model="local-70b", timeout_s=1.0),
        BackendConfig(name="secondary", url="http://127.0.0.1:0/v1", model="cloud-fast", timeout_s=1.0),
    ]
    client = AsyncLlmGuardClient(
        backends=backends,
        limiter=limiter,
        retry_policy=RetryPolicy(max_attempts=1),
        hedge_delay_s=0.010 if hedged else None,
        transport=mock_transport,
    )

    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []

    async def worker(i: int) -> None:
        async with sem:
            t0 = time.perf_counter()
            await client.chat_completion({"messages": [{"role": "user", "content": f"q{i}"}]}, estimated_tokens=400)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(total_calls)))
    wall_s = time.perf_counter() - t_start
    latencies_ms.sort()

    return {
        "mode": "hedged" if hedged else "unhedged",
        "total_calls": total_calls,
        "concurrency": concurrency,
        "wall_s": round(wall_s, 4),
        "calls_per_sec": round(total_calls / wall_s, 1),
        "p50_ms": round(statistics.median(latencies_ms), 2),
        "p95_ms": round(_percentile(latencies_ms, 95), 2),
        "p99_ms": round(_percentile(latencies_ms, 99), 2),
        "hedged_secondary_wins": client.metrics["hedged_wins_secondary_total"],
        "tokens_reconciled": client.metrics["tokens_actual_total"],
    }


def main() -> None:
    unhedged = asyncio.run(_run_suite(hedged=False))
    hedged = asyncio.run(_run_suite(hedged=True))
    p95_reduction_pct = round(
        ((unhedged["p95_ms"] - hedged["p95_ms"]) / unhedged["p95_ms"]) * 100.0,
        1,
    )
    print(json.dumps({"unhedged": unhedged, "hedged": hedged, "p95_reduction_pct": p95_reduction_pct}, indent=2))


if __name__ == "__main__":
    main()
