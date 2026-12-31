# python-async-llm-guard

Zero-dependency Python 3.11+ `asyncio` resilience toolkit for high-concurrency LLM and OpenAI-compatible API clients:

- **Lock-free-sleep dual `AsyncTokenBucket`** (RPM + TPM) with FIFO virtual-debt reservation (cancellation-safe refund), bidirectional `reconcile_tokens` (refunding underages and debiting token overages via `consume_overage`), and synthetic-clock support.
- **Single-probe `CircuitBreaker`** (`CLOSED -> OPEN -> HALF_OPEN`) with `abort_probe()` and `asyncio.CancelledError` isolation (hedged loser cancellations never falsely trip breakers or wedge `HALF_OPEN` probes).
- **Per-backend `max_in_flight` concurrency bulkheads** (`asyncio.Semaphore`) plus custom `headers` and `X-Request-ID` propagation.
- **Real-time SSE (`text/event-stream`) streaming (`stream_chat_completion`)** with pre-first-byte retries/failover, clean early-cancel bulkhead release, and post-stream usage reconciliation.
- **SSE parser resilience** that assembles multiline `data:` events, discards malformed/non-object events without aborting healthy streams, and exposes `llm_guard_sse_malformed_events_total` telemetry.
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
| Unhedged Primary | `2,556.6 calls/s` | `2.40 ms` | `55.43 ms` | `57.03 ms` | `72,000` |
| Hedged (`10 ms` delay) | `7,798.2 calls/s` | `2.26 ms` | `12.49 ms` | `12.74 ms` | `72,000` |

`pytest -q` passes **21/21 tests** in **5.40s** (including malformed/multiline SSE recovery, hedged-cancellation breaker safety, FIFO virtual-debt cancel refunds, failed-call token refunds, full Prometheus `# TYPE` validation, and live HTTP/SSE proxy gateway guards). The benchmark's speculative hedging cuts **p95 tail latency by `77.5%`** (`55.43 -> 12.49 ms`) with zero leaked tasks.
