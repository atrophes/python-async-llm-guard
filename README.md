# python-async-llm-guard

Zero-dependency Python 3.11+ `asyncio` resilience toolkit for high-concurrency LLM and OpenAI-compatible API clients:

- **Lock-free-sleep dual `AsyncTokenBucket`** (RPM + TPM) with FIFO virtual-debt reservation (cancellation-safe refund), bidirectional `reconcile_tokens` (refunding underages and debiting token overages via `consume_overage`), and synthetic-clock support.
- **Single-probe `CircuitBreaker`** (`CLOSED -> OPEN -> HALF_OPEN`) with `abort_probe()` and `asyncio.CancelledError` isolation (hedged loser cancellations never falsely trip breakers or wedge `HALF_OPEN` probes).
- **Per-backend `max_in_flight` concurrency bulkheads** (`asyncio.Semaphore`) plus custom `headers` and `X-Request-ID` propagation.
- **Real-time SSE (`text/event-stream`) streaming (`stream_chat_completion`)** with pre-first-byte retries/failover, clean early-cancel bulkhead release, and post-stream usage reconciliation.
- **Speculative `hedged_call`** (`FIRST_COMPLETED`) with deterministic cancellation cleanup (zero unretrieved task exceptions).
- **Jittered `RetryPolicy`** respecting `Retry-After` headers on `429`/`503` while failing fast on `400`/`401`/`403`/`422`.
- **Native Prometheus exposition & health snapshots** via `AsyncLlmGuardClient.render_prometheus()` (full `# HELP`/`# TYPE` metadata, cooldown-consistent `llm_guard_backend_circuit_open`, `llm_guard_backend_latency_ms_{sum,count}`, and `llm_guard_tokens_refunded_on_error_total`) and `health_snapshot()`.
- **Zero-dependency HTTP/SSE proxy gateway (`src/proxy_server.py`)** exposing `POST /v1/chat/completions` (JSON + live SSE streaming with `Retry-After` propagation across `BackendHttpError` and `GuardExhaustedError.last_exc`, plus downstream disconnect pump cancellation), `GET /v1/models`, `GET`/`HEAD` `/healthz` & `/metrics`, `405 Allow` method guards, `1 MiB` `413` body bounds, empty-`messages`/non-dict-message/`bool`-`max_tokens`/over-capacity `400` guards, CRLF-safe `X-Request-ID`, and `nosniff`/`DENY`/`no-referrer` security headers.

## Quick Verification

```bash
pytest -v tests/test_async_guard.py
python3 -m src.bench
python3 -m src.proxy_server --port 8080 --primary-url http://127.0.0.1:11434/v1/chat/completions
```

## Observed Benchmark (Apple Silicon, Python 3.11.9, 600 calls @ concurrency 40, 20% 55ms tail stalls)

| Mode | Throughput | p50 Latency | p95 Latency | p99 Latency | Tokens Reconciled |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unhedged Primary | `2,543.6–2,572.3 calls/s` | `2.44–2.67 ms` | `55.47–55.67 ms` | `56.81–57.06 ms` | `72,000` |
| Hedged (`10 ms` delay) | `7,422.5–7,780.5 calls/s` | `2.31–2.57 ms` | `12.56–12.87 ms` | `12.82–13.53 ms` | `72,000` |

`pytest -v tests/test_async_guard.py` passes **20/20 tests** (including hedged-cancellation breaker safety & `HALF_OPEN` `abort_probe()`, FIFO virtual-debt cancel refunds, `BackendConfig`/duplicate-name validation, failed-call token refunds, hedged fail-fast `400`, 3-backend hedged failover accounting, full Prometheus `# TYPE` validation, and live HTTP/SSE proxy gateway with `GET /v1/models`, `HEAD`, `405 Allow`, `Retry-After` forwarding, `413`/`400` guards, and early stream cancellation), and speculative hedging cuts **p95 tail latency by `76.9%–77.4%`** (`55.40 -> 12.69 ms` / `77.1%` latest) with zero leaked tasks.
