# python-async-llm-guard

Zero-dependency Python 3.11+ `asyncio` resilience toolkit for high-concurrency LLM and OpenAI-compatible API clients:

- **Lock-free-sleep dual `AsyncTokenBucket`** (RPM + TPM) with bidirectional `reconcile_tokens` (refunding underages and debiting token overages via `consume_overage`) and synthetic-clock support.
- **Single-probe `CircuitBreaker`** (`CLOSED -> OPEN -> HALF_OPEN`) preventing thundering-herd probe storms.
- **Per-backend `max_in_flight` concurrency bulkheads** (`asyncio.Semaphore`) plus custom `headers` and `X-Request-ID` propagation.
- **Real-time SSE (`text/event-stream`) streaming (`stream_chat_completion`)** with pre-first-byte retries/failover, clean early-cancel bulkhead release, and post-stream usage reconciliation.
- **Speculative `hedged_call`** (`FIRST_COMPLETED`) with deterministic cancellation cleanup (zero unretrieved task exceptions).
- **Jittered `RetryPolicy`** respecting `Retry-After` headers on `429`/`503` while failing fast on `400`/`401`/`403`/`422`.
- **Native Prometheus exposition** via `AsyncLlmGuardClient.render_prometheus()`.

## Quick Verification

```bash
pytest -v tests/test_async_guard.py
python3 -m src.bench
```

## Observed Benchmark (Apple Silicon, Python 3.11.9, 600 calls @ concurrency 40, 20% 55ms tail stalls)

| Mode | Throughput | p50 Latency | p95 Latency | p99 Latency | Tokens Reconciled |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unhedged Primary | `2,572.3 calls/s` | `2.44 ms` | `55.47 ms` | `57.06 ms` | `72,000` |
| Hedged (`10 ms` delay) | `7,780.5 calls/s` | `2.31 ms` | `12.56 ms` | `12.82 ms` | `72,000` |

`pytest -v tests/test_async_guard.py` passes **12/12 tests** (`2.22s`, including live HTTP/SSE failover and early stream cancellation), and speculative hedging cuts **p95 tail latency by `77.4%`** (`55.47 ms -> 12.56 ms`) with zero leaked tasks.
