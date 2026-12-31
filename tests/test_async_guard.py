"""Unit and local HTTP integration tests for python-async-llm-guard."""

from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import random
import threading
import time
import urllib.error
import urllib.request

import pytest

from src.async_guard import (
    AsyncLlmGuardClient,
    AsyncTokenBucket,
    BackendConfig,
    BackendHttpError,
    BucketTimeoutError,
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    DualRateLimiter,
    GuardExhaustedError,
    RetryPolicy,
    hedged_call,
)
from src.proxy_server import GuardProxyServer


def test_bucket_sleeps_outside_lock() -> None:
    async def run() -> None:
        # Start empty after draining burst=1; 50 tokens/sec -> 4 concurrent acquires of 1
        # need 0.08s serialized if lock held during sleep, or ~0.08s? Wait: if 4 callers acquire
        # simultaneously when bucket has 4 tokens left after refill: use rate=100/s, cap=1, drain 1,
        # actually test concurrent acquire(0.5) with cap=2 vs blocking inside lock:
        # Better: check that acquiring 20 tokens across 5 tasks at rate=100/s, cap=4 completes well
        # below naive sum-of-sleeps when bucket has initial burst=4 and tasks don't block lock.
        bucket = AsyncTokenBucket(rate_per_sec=100.0, capacity=4.0)
        await bucket.acquire(4.0)

        t0 = time.monotonic()
        # Each asks for 1 token; total 4 tokens needed at 100/s = ~0.04s wall time,
        # whereas serializing 1+2+3+4 waits under lock would take ~0.10s.
        results = await asyncio.gather(*(bucket.acquire(1.0, timeout_s=1.0) for _ in range(4)))
        elapsed = time.monotonic() - t0
        assert len(results) == 4
        assert elapsed < 0.095

    asyncio.run(run())


def test_dual_limiter_enforces_and_refunds_unused_tokens() -> None:
    async def run() -> None:
        limiter = DualRateLimiter(rpm=600, tpm=6000, rpm_burst=10, tpm_burst=1000)
        await limiter.acquire(estimated_tokens=800, timeout_s=0.5)
        avail_after_reserve = await limiter.tok_bucket.available()
        assert avail_after_reserve < 250

        await limiter.reconcile_tokens(estimated_tokens=800, actual_tokens=150)
        avail_after_refund = await limiter.tok_bucket.available()
        assert avail_after_refund >= 840

    asyncio.run(run())


def test_bucket_timeout_leaves_no_ghost_deduction() -> None:
    async def run() -> None:
        limiter = DualRateLimiter(rpm=600, tpm=60, rpm_burst=5, tpm_burst=100)
        # Drain TPM bucket completely so next TPM acquire times out, checking RPM is refunded.
        await limiter.tok_bucket.acquire(100.0)
        rpm_before = await limiter.req_bucket.available()
        with pytest.raises(BucketTimeoutError):
            await limiter.acquire(estimated_tokens=80, timeout_s=0.02)
        rpm_after = await limiter.req_bucket.available()
        assert rpm_after >= rpm_before - 0.01

    asyncio.run(run())


def test_circuit_breaker_single_half_open_probe() -> None:
    async def run() -> None:
        now = 100.0
        breaker = CircuitBreaker("primary", failure_threshold=2, recovery_timeout_s=5.0, clock=lambda: now)

        assert await breaker.before_call() is False
        await breaker.record_failure()
        assert breaker.state is CircuitState.CLOSED
        await breaker.record_failure()
        assert breaker.state is CircuitState.OPEN

        with pytest.raises(CircuitOpenError):
            await breaker.before_call()

        now = 106.0
        assert await breaker.before_call() is True
        assert breaker.state is CircuitState.HALF_OPEN

        # Second concurrent caller must be blocked while first probe is in flight.
        with pytest.raises(CircuitOpenError):
            await breaker.before_call()

        await breaker.record_success()
        assert breaker.state is CircuitState.CLOSED

    asyncio.run(run())


def test_hedged_call_fast_primary_never_launches_secondary() -> None:
    async def run() -> None:
        secondary_started = 0

        async def primary() -> str:
            await asyncio.sleep(0.002)
            return "fast-primary"

        async def secondary() -> str:
            nonlocal secondary_started
            secondary_started += 1
            return "secondary"

        res, winner = await hedged_call(primary, secondary, hedge_delay_s=0.05)
        assert res == "fast-primary"
        assert winner == "primary"
        assert secondary_started == 0

    asyncio.run(run())


def test_hedged_call_slow_primary_wins_via_secondary_and_drains_cleanly() -> None:
    async def run() -> None:
        primary_cancelled = False

        async def slow_primary() -> str:
            nonlocal primary_cancelled
            try:
                await asyncio.sleep(0.5)
                return "late-primary"
            except asyncio.CancelledError:
                primary_cancelled = True
                raise

        async def fast_secondary() -> str:
            await asyncio.sleep(0.003)
            return "fast-secondary"

        res, winner = await hedged_call(slow_primary, fast_secondary, hedge_delay_s=0.01)
        assert res == "fast-secondary"
        assert winner == "secondary"
        assert primary_cancelled is True

    asyncio.run(run())


def test_retry_policy_honors_retry_after_and_skips_400() -> None:
    policy = RetryPolicy(max_attempts=3, base_delay_s=0.01, max_delay_s=0.5, rng=random.Random(42))
    exc_429 = BackendHttpError(429, "rate limited", retry_after_s=0.25)
    exc_400 = BackendHttpError(400, "bad prompt")
    assert policy.is_retryable(exc_429) is True
    assert policy.compute_delay(0, exc_429) == pytest.approx(0.25)
    assert policy.is_retryable(exc_400) is False


def test_live_local_http_failover_and_prometheus_metrics() -> None:
    class MockHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/fail503":
                self.send_response(503)
                self.send_header("Retry-After", "0.01")
                self.end_headers()
                self.wfile.write(b'{"error":"overloaded"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            resp = {
                "id": "ok-1",
                "model": body.get("model"),
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"total_tokens": 110},
            }
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def run() -> None:
        limiter = DualRateLimiter(rpm=600, tpm=60000, rpm_burst=20, tpm_burst=20000)
        client = AsyncLlmGuardClient(
            backends=[
                BackendConfig(name="gpu-a", url=f"http://127.0.0.1:{port}/fail503", model="llama-8b", failure_threshold=1),
                BackendConfig(name="gpu-b", url=f"http://127.0.0.1:{port}/v1/chat/completions", model="llama-70b"),
            ],
            limiter=limiter,
            retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0.005, max_delay_s=0.02),
        )
        res = await client.chat_completion({"messages": [{"role": "user", "content": "hi"}]}, estimated_tokens=500)
        assert res["model"] == "llama-70b"
        assert client.breakers["gpu-a"].state is CircuitState.OPEN
        assert client.metrics["failovers_total"] == 1
        assert client.metrics["tokens_actual_total"] == 110
        prom = client.render_prometheus()
        assert 'llm_guard_backend_circuit_open{backend="gpu-a"} 1' in prom
        assert "llm_guard_failovers_total 1" in prom

    try:
        asyncio.run(run())
    finally:
        server.shutdown()
        server.server_close()


def test_dual_limiter_synthetic_clock_and_overage_debit() -> None:
    async def run() -> None:
        now = 50.0
        limiter = DualRateLimiter(
            rpm=60,
            tpm=600,
            rpm_burst=1,
            tpm_burst=100,
            clock=lambda: now,
        )
        # Acquire 80 tokens, then consume 120 actual tokens -> -20 overage debt.
        await limiter.acquire(estimated_tokens=80, timeout_s=0.1)
        await limiter.reconcile_tokens(estimated_tokens=80, actual_tokens=120)
        avail_after_overage = await limiter.tok_bucket.available()
        assert avail_after_overage == pytest.approx(-20.0)

        # Synthetic clock did not advance, so immediate acquire(10) sees deficit=30 (3.0s @ 10/s) and times out cleanly.
        with pytest.raises(BucketTimeoutError):
            await limiter.acquire(estimated_tokens=10, timeout_s=0.5)

        # Advance synthetic clock by 4s -> +40 tokens refilled (-20 + 40 = 20), plus RPM refilled (+4 -> capped at 1).
        now = 54.0
        await limiter.acquire(estimated_tokens=10, timeout_s=0.1)
        assert await limiter.tok_bucket.available() == pytest.approx(10.0)

    asyncio.run(run())


def test_backend_concurrency_bulkhead_and_headers() -> None:
    seen_headers: list[dict[str, str]] = []
    lock = threading.Lock()

    class MockHeaderHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with lock:
                seen_headers.append(
                    {
                        "label": self.headers.get("X-Client-Label", ""),
                        "req_id": self.headers.get("X-Request-ID", ""),
                    }
                )
            time.sleep(0.03)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"id":"ok","usage":{"total_tokens":50}}')

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHeaderHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def run() -> None:
        client = AsyncLlmGuardClient(
            backends=[
                BackendConfig(
                    name="capped",
                    url=f"http://127.0.0.1:{port}/v1/chat/completions",
                    model="m1",
                    headers={"X-Client-Label": "test-client"},
                    max_in_flight=2,
                )
            ]
        )
        t0 = time.monotonic()
        await asyncio.gather(
            *(
                client.chat_completion(
                    {"messages": [{"role": "user", "content": f"hi {i}"}]},
                    request_id=f"trace-{i}",
                )
                for i in range(4)
            )
        )
        elapsed = time.monotonic() - t0
        # 4 calls of ~30ms with max_in_flight=2 must take >= 2 batches (~0.06s), not 1 batch (~0.03s).
        assert elapsed >= 0.055
        assert len(seen_headers) == 4
        assert all(h["label"] == "test-client" for h in seen_headers)
        assert {h["req_id"] for h in seen_headers} == {"trace-0", "trace-1", "trace-2", "trace-3"}
        prom = client.render_prometheus()
        assert 'llm_guard_backend_in_flight{backend="capped"} 0' in prom

    try:
        asyncio.run(run())
    finally:
        server.shutdown()
        server.server_close()


def test_live_sse_streaming_failover_and_usage_reconciliation() -> None:
    class MockSseHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/fail503":
                self.send_response(503)
                self.send_header("Retry-After", "0.005")
                self.end_headers()
                self.wfile.write(b'{"error":"busy"}')
                return
            assert body.get("stream") is True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            chunks = [
                'data: {"id":"c1","choices":[{"delta":{"content":"Hello"}}]}\n\n',
                'data: {"id":"c2","choices":[{"delta":{"content":" world"}}]}\n\n',
                'data: {"id":"c3","choices":[],"usage":{"total_tokens":95}}\n\n',
                "data: [DONE]\n\n",
            ]
            for line in chunks:
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.005)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockSseHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def run() -> None:
        limiter = DualRateLimiter(rpm=600, tpm=60000, rpm_burst=10, tpm_burst=1000)
        client = AsyncLlmGuardClient(
            backends=[
                BackendConfig(
                    name="sse-primary",
                    url=f"http://127.0.0.1:{port}/fail503",
                    model="fast",
                    failure_threshold=1,
                ),
                BackendConfig(
                    name="sse-backup",
                    url=f"http://127.0.0.1:{port}/v1/chat/completions",
                    model="backup",
                    max_in_flight=2,
                ),
            ],
            limiter=limiter,
            retry_policy=RetryPolicy(max_attempts=1),
        )
        pieces: list[str] = []
        async for chunk in client.stream_chat_completion(
            {"messages": [{"role": "user", "content": "stream test"}]},
            estimated_tokens=500,
        ):
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {}).get("content")
                if delta:
                    pieces.append(delta)

        assert "".join(pieces) == "Hello world"
        assert client.breakers["sse-primary"].state is CircuitState.OPEN
        assert client.metrics["failovers_total"] == 1
        assert client.metrics["stream_chunks_total"] == 3
        assert client.metrics["tokens_actual_total"] == 95
        assert await limiter.tok_bucket.available() >= 900.0
        assert "llm_guard_stream_chunks_total 3" in client.render_prometheus()

    try:
        asyncio.run(run())
    finally:
        server.shutdown()
        server.server_close()


def test_sse_early_cancellation_releases_bulkhead_cleanly() -> None:
    class SlowSseHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for i in range(20):
                    self.wfile.write(
                        f'data: {{"id":"s-{i}","choices":[{{"delta":{{"content":"tok{i}"}}}}]}}\n\n'.encode("utf-8")
                    )
                    self.wfile.flush()
                    time.sleep(0.02)
            except OSError:
                return

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowSseHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def run() -> None:
        client = AsyncLlmGuardClient(
            backends=[
                BackendConfig(
                    name="sse-only",
                    url=f"http://127.0.0.1:{port}/v1/chat/completions",
                    model="stream-model",
                    max_in_flight=1,
                )
            ]
        )
        stream = client.stream_chat_completion({"messages": [{"role": "user", "content": "stop early"}]})
        first = await anext(stream)
        assert first["id"] == "s-0"
        await stream.aclose()

        # Bulkhead slot (max_in_flight=1) and breaker must remain healthy after early client abort.
        assert client._in_flight["sse-only"] == 0
        assert client.breakers["sse-only"].state is CircuitState.CLOSED
        stream2 = client.stream_chat_completion({"messages": [{"role": "user", "content": "second"}]})
        second = await anext(stream2)
        assert second["id"] == "s-0"
        await stream2.aclose()
        assert client._in_flight["sse-only"] == 0

    try:
        asyncio.run(run())
    finally:
        server.shutdown()
        server.server_close()


def test_sse_malformed_and_multiline_events_are_discarded_without_abort() -> None:
    class ResilientSseHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                b'data: {"id":"first","choices":[]}\n\n',
                b"data: {not-json}\n\n",
                b"data: []\n\n",
                b'data: {\n',
                b'data:   "id": "multiline",\n',
                b'data:   "choices": []\n',
                b"data: }\n\n",
                b"data: [DONE]\n\n",
            ]
            for event in events:
                self.wfile.write(event)
                self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), ResilientSseHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def run() -> None:
        client = AsyncLlmGuardClient(
            backends=[
                BackendConfig(
                    name="resilient-sse",
                    url=f"http://127.0.0.1:{port}/v1/chat/completions",
                    model="stream-model",
                )
            ]
        )
        chunks = [
            chunk
            async for chunk in client.stream_chat_completion(
                {"messages": [{"role": "user", "content": "parse this"}]}
            )
        ]
        assert [chunk["id"] for chunk in chunks] == ["first", "multiline"]
        assert client.metrics["sse_malformed_events_total"] == 2
        assert "llm_guard_sse_malformed_events_total 2" in client.render_prometheus()

    try:
        asyncio.run(run())
    finally:
        server.shutdown()
        server.server_close()


def test_failed_calls_refund_tokens_and_hedged_400_fails_fast() -> None:
    calls: list[str] = []

    async def mock_transport(backend: BackendConfig, payload: dict) -> dict:
        calls.append(backend.name)
        if backend.name in {"p1", "p2"}:
            raise BackendHttpError(400, "invalid prompt")
        return {"id": "should-not-run", "usage": {"total_tokens": 10}}

    async def run() -> None:
        limiter = DualRateLimiter(rpm=600, tpm=6000, rpm_burst=20, tpm_burst=1000)
        async with AsyncLlmGuardClient(
            backends=[
                BackendConfig(name="p1", url="http://127.0.0.1:0/v1", model="m1"),
                BackendConfig(name="p2", url="http://127.0.0.1:0/v1", model="m2"),
                BackendConfig(name="p3", url="http://127.0.0.1:0/v1", model="m3"),
            ],
            limiter=limiter,
            retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0.001),
            hedge_delay_s=0.01,
            transport=mock_transport,
        ) as client:
            assert client._build_headers(
                BackendConfig(name="x", url="http://127.0.0.1", model="m", headers={"x-request-id": "custom"}),
                "auto-id",
            ) == {"x-request-id": "custom"}

            with pytest.raises(BackendHttpError) as exc_info:
                await client.chat_completion({"messages": [{"role": "user", "content": "bad"}]}, estimated_tokens=700)
            assert exc_info.value.status == 400
            # Must NOT fall through to p3 on non-retryable 400.
            assert "p3" not in calls
            assert await limiter.tok_bucket.available() == pytest.approx(1000.0, abs=5.0)
            assert client.metrics["tokens_refunded_on_error_total"] == 700
            snap = client.health_snapshot()
            assert snap["ok"] is True
            assert 'llm_guard_backend_latency_ms_count{backend="p1"}' in client.render_prometheus()

    asyncio.run(run())


def test_http_proxy_server_json_sse_health_and_security_guards() -> None:
    class MockUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"id":"s1","choices":[{"delta":{"content":"Hi"}}]}\n\n')
                self.wfile.write(b'data: {"id":"s2","choices":[],"usage":{"total_tokens":42}}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "id": "proxy-ok",
                        "echo_req_id": self.headers.get("X-Request-ID"),
                        "usage": {"total_tokens": 55},
                    }
                ).encode("utf-8")
            )

        def log_message(self, format: str, *args: object) -> None:
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    up_port = upstream.server_address[1]
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    client = AsyncLlmGuardClient(
        backends=[BackendConfig(name="up", url=f"http://127.0.0.1:{up_port}/v1/chat/completions", model="m1")],
        limiter=DualRateLimiter(rpm=600, tpm=60_000, rpm_burst=20, tpm_burst=10_000),
    )
    proxy = GuardProxyServer(client, host="127.0.0.1", port=0, max_request_bytes=256)
    port = proxy.start()
    try:
        # 1. Buffered JSON completion + security headers
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "ping"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Request-ID": "trace-proxy-1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
            assert r.headers.get("X-Content-Type-Options") == "nosniff"
            assert r.headers.get("X-Frame-Options") == "DENY"
            data = json.loads(r.read().decode("utf-8"))
            assert data["echo_req_id"] == "trace-proxy-1"

        # 2. Live SSE streaming through proxy
        sse_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "stream"}], "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(sse_req, timeout=5) as r:
            raw_sse = r.read().decode("utf-8")
            assert '"content": "Hi"' in raw_sse
            assert "data: [DONE]" in raw_sse

        # 3. 413 oversized body guard
        big_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "x" * 400}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as err413:
            urllib.request.urlopen(big_req, timeout=5)
        assert err413.value.code == 413

        # 4. /healthz and /metrics
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["metrics"]["tokens_actual_total"] == 97
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            prom = r.read().decode("utf-8")
            assert 'llm_guard_backend_latency_ms_count{backend="up"} 2' in prom
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()


def test_guard_exhausted_refunds_tokens_and_proxy_rejects_chunked() -> None:
    async def run() -> None:
        async def failing_transport(backend: BackendConfig, payload: dict) -> dict:
            raise BackendHttpError(503, "down")

        limiter = DualRateLimiter(rpm=600, tpm=6000, rpm_burst=20, tpm_burst=1000)
        client = AsyncLlmGuardClient(
            backends=[BackendConfig(name="b1", url="http://127.0.0.1:0/v1", model="m1")],
            limiter=limiter,
            retry_policy=RetryPolicy(max_attempts=1),
            transport=failing_transport,
        )
        with pytest.raises(GuardExhaustedError):
            await client.chat_completion({"messages": [{"role": "user", "content": "hi"}]}, estimated_tokens=600)
        assert await limiter.tok_bucket.available() == pytest.approx(1000.0, abs=5.0)
        assert client.metrics["tokens_refunded_on_error_total"] == 600

    asyncio.run(run())

    client = AsyncLlmGuardClient(
        backends=[BackendConfig(name="up", url="http://127.0.0.1:1/v1", model="m1")],
    )
    proxy = GuardProxyServer(client, host="127.0.0.1", port=0)
    port = proxy.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=b"{}",
            headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as err400:
            urllib.request.urlopen(req, timeout=5)
        assert err400.value.code == 400
    finally:
        proxy.close()


def test_hedged_fallthrough_counts_failover_and_prometheus_types() -> None:
    async def run() -> None:
        async def mock_transport(backend: BackendConfig, payload: dict) -> dict:
            if backend.name in {"p1", "p2"}:
                raise BackendHttpError(503, "busy")
            return {"id": "p3-ok", "usage": {"total_tokens": 40}}

        client = AsyncLlmGuardClient(
            backends=[
                BackendConfig(name="p1", url="http://127.0.0.1:0/v1", model="m1"),
                BackendConfig(name="p2", url="http://127.0.0.1:0/v1", model="m2"),
                BackendConfig(name="p3", url="http://127.0.0.1:0/v1", model="m3"),
            ],
            retry_policy=RetryPolicy(max_attempts=1),
            hedge_delay_s=0.005,
            transport=mock_transport,
        )
        res = await client.chat_completion({"messages": [{"role": "user", "content": "hi"}]})
        assert res["id"] == "p3-ok"
        assert client.metrics["failovers_total"] == 1
        prom = client.render_prometheus()
        assert "# TYPE llm_guard_failovers_total counter" in prom
        assert "# TYPE llm_guard_backend_in_flight gauge" in prom
        assert "# TYPE llm_guard_backend_latency_ms_count counter" in prom

    asyncio.run(run())


def test_proxy_rejects_bool_max_tokens_empty_messages_and_forwards_sse_retry_after() -> None:
    class Mock503Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(503)
            self.send_header("Retry-After", "4")
            self.end_headers()
            self.wfile.write(b'{"error":"overloaded"}')

        def log_message(self, format: str, *args: object) -> None:
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Mock503Upstream)
    up_port = upstream.server_address[1]
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    limiter = DualRateLimiter(rpm=600, tpm=60000, rpm_burst=20, tpm_burst=1000)
    client = AsyncLlmGuardClient(
        backends=[BackendConfig(name="up", url=f"http://127.0.0.1:{up_port}/v1/chat/completions", model="m1")],
        limiter=limiter,
        retry_policy=RetryPolicy(max_attempts=1),
    )
    proxy = GuardProxyServer(client, host="127.0.0.1", port=0)
    port = proxy.start()
    try:
        # Empty messages list must return 400
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as err_empty:
            urllib.request.urlopen(bad_req, timeout=5)
        assert err_empty.value.code == 400

        # SSE upstream 503 must forward Retry-After header and refund tokens (not treat bool max_tokens=True as 1)
        sse_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": True, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as err_sse:
            urllib.request.urlopen(sse_req, timeout=5)
        assert err_sse.value.code == 502
        assert err_sse.value.headers.get("Retry-After") == "4"
        assert client.metrics["tokens_refunded_on_error_total"] == 500
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()


def test_hedged_cancellation_does_not_trip_breaker_and_abort_probe_unwedges_half_open() -> None:
    async def run() -> None:
        async def slow_primary_transport(backend: BackendConfig, payload: dict) -> dict:
            if backend.name == "primary":
                await asyncio.sleep(0.25)
                return {"id": "late", "usage": {"total_tokens": 10}}
            await asyncio.sleep(0.002)
            return {"id": "fast-sec", "usage": {"total_tokens": 10}}

        client = AsyncLlmGuardClient(
            backends=[
                BackendConfig(
                    name="primary",
                    url="http://127.0.0.1:0/v1",
                    model="m1",
                    failure_threshold=1,
                    recovery_timeout_s=10.0,
                ),
                BackendConfig(name="secondary", url="http://127.0.0.1:0/v1", model="m2"),
            ],
            retry_policy=RetryPolicy(max_attempts=1),
            hedge_delay_s=0.01,
            transport=slow_primary_transport,
        )
        for _ in range(3):
            res = await client.chat_completion({"messages": [{"role": "user", "content": "hi"}]})
            assert res["id"] == "fast-sec"
        assert client.breakers["primary"].state is CircuitState.CLOSED
        assert client.metrics["backend_errors_total:primary"] == 0

        # Verify cancelling an in-flight HALF_OPEN probe releases the probe slot cleanly.
        now = 10.0
        probe_started = asyncio.Event()

        async def probe_transport(backend: BackendConfig, payload: dict) -> dict:
            if payload.get("fail"):
                raise BackendHttpError(503, "down")
            if payload.get("hang"):
                probe_started.set()
                await asyncio.sleep(1.0)
            return {"id": "recovered", "usage": {"total_tokens": 5}}

        probe_client = AsyncLlmGuardClient(
            backends=[
                BackendConfig(
                    name="p",
                    url="http://127.0.0.1:0/v1",
                    model="m1",
                    failure_threshold=1,
                    recovery_timeout_s=5.0,
                )
            ],
            retry_policy=RetryPolicy(max_attempts=1),
            transport=probe_transport,
            clock=lambda: now,
        )
        with pytest.raises(GuardExhaustedError):
            await probe_client.chat_completion({"messages": [{"role": "user", "content": "x"}], "fail": True})
        assert 'llm_guard_backend_circuit_open{backend="p"} 1' in probe_client.render_prometheus()

        now = 16.0
        assert 'llm_guard_backend_circuit_open{backend="p"} 0' in probe_client.render_prometheus()
        task = asyncio.create_task(
            probe_client.chat_completion({"messages": [{"role": "user", "content": "probe"}], "hang": True})
        )
        await probe_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Subsequent probe must succeed instead of raising CircuitOpenError ("probe already in flight").
        ok = await probe_client.chat_completion({"messages": [{"role": "user", "content": "recover"}]})
        assert ok["id"] == "recovered"
        assert probe_client.breakers["p"].state is CircuitState.CLOSED

    asyncio.run(run())


def test_virtual_debt_cancel_refund_and_config_validation() -> None:
    with pytest.raises(ValueError):
        BackendConfig(name=" ", url="http://127.0.0.1:80/v1", model="m")
    with pytest.raises(ValueError):
        BackendConfig(name="bad-url", url="ftp://127.0.0.1/v1", model="m")
    with pytest.raises(ValueError):
        BackendConfig(name="bad-timeout", url="http://127.0.0.1:80/v1", model="m", timeout_s=0.0)
    with pytest.raises(ValueError):
        AsyncLlmGuardClient(
            backends=[
                BackendConfig(name="dup", url="http://127.0.0.1:80/v1", model="m1"),
                BackendConfig(name="dup", url="http://127.0.0.1:81/v1", model="m2"),
            ]
        )

    async def run() -> None:
        bucket = AsyncTokenBucket(rate_per_sec=10.0, capacity=4.0)
        await bucket.acquire(4.0)
        waiter = asyncio.create_task(bucket.acquire(2.0, timeout_s=2.0))
        await asyncio.sleep(0.01)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert await bucket.available() >= 0.0

    asyncio.run(run())


def test_proxy_models_head_405_and_validation() -> None:
    client = AsyncLlmGuardClient(
        backends=[
            BackendConfig(name="primary", url="http://127.0.0.1:1/v1", model="llama-3.3-70b"),
            BackendConfig(name="backup", url="http://127.0.0.1:1/v1", model="gpt-4o-mini"),
        ],
        limiter=DualRateLimiter(rpm=600, tpm=6000, rpm_burst=20, tpm_burst=1000),
    )
    proxy = GuardProxyServer(client, host="127.0.0.1", port=0)
    port = proxy.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            assert r.status == 200
            models = json.loads(r.read().decode("utf-8"))
            assert models["object"] == "list"
            assert [m["id"] for m in models["data"]] == ["llama-3.3-70b", "gpt-4o-mini"]

        for path in ("/healthz", "/metrics", "/v1/models"):
            head_req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="HEAD")
            with urllib.request.urlopen(head_req, timeout=5) as r:
                assert r.status == 200
                assert r.read() == b""

        with pytest.raises(urllib.error.HTTPError) as err_get_chat:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=5)
        assert err_get_chat.value.code == 405
        assert err_get_chat.value.headers.get("Allow") == "POST"

        bad_post = urllib.request.Request(
            f"http://127.0.0.1:{port}/healthz", data=b"{}", method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as err_post_health:
            urllib.request.urlopen(bad_post, timeout=5)
        assert err_post_health.value.code == 405
        assert err_post_health.value.headers.get("Allow") == "GET, HEAD"

        non_dict_msg = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": ["not-a-dict"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as err_msg:
            urllib.request.urlopen(non_dict_msg, timeout=5)
        assert err_msg.value.code == 400

        over_cap = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 99999}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as err_cap:
            urllib.request.urlopen(over_cap, timeout=5)
        assert err_cap.value.code == 400
    finally:
        proxy.close()
