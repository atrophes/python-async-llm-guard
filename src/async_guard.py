"""Clean-room, zero-dependency Python asyncio guardrails for LLM & HTTP APIs."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
import json
import random
import threading
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid


class BucketTimeoutError(TimeoutError):
    """Raised when rate-limit capacity cannot be acquired within timeout_s."""


class CircuitOpenError(RuntimeError):
    """Raised when a backend circuit breaker is OPEN or already probing HALF_OPEN."""


class GuardExhaustedError(RuntimeError):
    """Raised when all healthy backends and retries have been exhausted."""

    def __init__(self, message: str = "", last_exc: BaseException | None = None) -> None:
        super().__init__(message)
        self.last_exc = last_exc


class BackendHttpError(RuntimeError):
    """Structured HTTP error carrying status code and optional Retry-After."""

    def __init__(
        self,
        status: int,
        message: str = "",
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message or f"HTTP {status}")
        self.status = status
        self.retry_after_s = retry_after_s


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class AsyncTokenBucket:
    """Monotonic token bucket that releases its lock before awaiting refill.

    Holding an asyncio.Lock across asyncio.sleep() serializes concurrent callers
    and inflates queue tail latency. Here, each caller reserves against the bucket's
    virtual debt horizon while holding the lock for nanoseconds, then sleeps outside
    the lock until its reservation matures.
    """

    def __init__(
        self,
        rate_per_sec: float,
        capacity: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_sec <= 0 or capacity <= 0:
            raise ValueError("rate_per_sec and capacity must be positive")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self._clock = clock
        self._tokens = float(capacity)
        self._last_refill = clock()
        self._lock = asyncio.Lock()

    def _refill(self, now: float) -> None:
        if now > self._last_refill:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
            self._last_refill = now

    async def acquire(self, amount: float = 1.0, timeout_s: float | None = None) -> float:
        """Reserve `amount` tokens and wait until available; returns wait seconds."""
        if amount < 0:
            raise ValueError("amount must be non-negative")
        if amount > self.capacity:
            raise ValueError(f"requested {amount} exceeds bucket capacity {self.capacity}")
        if amount == 0:
            return 0.0

        deadline = (self._clock() + timeout_s) if timeout_s is not None else None

        async with self._lock:
            now = self._clock()
            self._refill(now)
            if self._tokens >= amount:
                self._tokens -= amount
                return 0.0
            deficit = amount - self._tokens
            wait_s = deficit / self.rate_per_sec
            if deadline is not None:
                remaining = deadline - now
                if remaining <= 0 or wait_s > remaining:
                    raise BucketTimeoutError(
                        f"token bucket timeout (needed {wait_s:.4f}s, remaining {max(0.0, remaining):.4f}s)"
                    )
            # Reserve against the virtual debt horizon so concurrent callers sleep in parallel
            # without thundering-herd wakeups.
            self._tokens -= amount

        t0 = self._clock()
        try:
            await asyncio.sleep(wait_s)
        except BaseException:
            await self.refund(amount)
            raise
        return max(0.0, self._clock() - t0)

    async def refund(self, amount: float) -> float:
        """Return unused reserved tokens up to capacity; returns new balance."""
        if amount <= 0:
            return await self.available()
        async with self._lock:
            self._refill(self._clock())
            self._tokens = min(self.capacity, self._tokens + amount)
            return self._tokens

    async def consume_overage(self, amount: float) -> float:
        """Debit post-response token overages down to -capacity so future callers pace down."""
        if amount <= 0:
            return await self.available()
        async with self._lock:
            self._refill(self._clock())
            self._tokens = max(-self.capacity, self._tokens - amount)
            return self._tokens

    async def available(self) -> float:
        """Return current refilled token balance."""
        async with self._lock:
            self._refill(self._clock())
            return self._tokens


class DualRateLimiter:
    """Coordinated RPM + TPM rate limiter with rollback on partial timeout."""

    def __init__(
        self,
        rpm: float,
        tpm: float,
        rpm_burst: float | None = None,
        tpm_burst: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.req_bucket = AsyncTokenBucket(
            rate_per_sec=rpm / 60.0,
            capacity=rpm_burst if rpm_burst is not None else max(1.0, rpm / 6.0),
            clock=clock,
        )
        self.tok_bucket = AsyncTokenBucket(
            rate_per_sec=tpm / 60.0,
            capacity=tpm_burst if tpm_burst is not None else max(100.0, tpm / 6.0),
            clock=clock,
        )

    async def acquire(self, estimated_tokens: int, timeout_s: float | None = None) -> float:
        t0 = self._clock()
        waited_req = await self.req_bucket.acquire(1.0, timeout_s=timeout_s)
        rem_timeout = None if timeout_s is None else max(0.0, timeout_s - (self._clock() - t0))
        try:
            waited_tok = await self.tok_bucket.acquire(float(estimated_tokens), timeout_s=rem_timeout)
        except Exception:
            await self.req_bucket.refund(1.0)
            raise
        return waited_req + waited_tok

    async def reconcile_tokens(self, estimated_tokens: int, actual_tokens: int) -> None:
        delta = estimated_tokens - actual_tokens
        if delta > 0:
            await self.tok_bucket.refund(float(delta))
        elif delta < 0:
            await self.tok_bucket.consume_overage(float(-delta))


class CircuitBreaker:
    """Single-probe CLOSED -> OPEN -> HALF_OPEN breaker."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._half_open_in_flight = False
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        return self._state

    async def before_call(self) -> bool:
        """Authorize a call; returns True if this call is the single HALF_OPEN probe."""
        async with self._lock:
            now = self._clock()
            if self._state is CircuitState.CLOSED:
                return False
            if self._state is CircuitState.OPEN:
                if (now - self._opened_at) >= self.recovery_timeout_s:
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_in_flight = True
                    return True
                raise CircuitOpenError(f"circuit {self.name} is OPEN")
            if self._half_open_in_flight:
                raise CircuitOpenError(f"circuit {self.name} probe already in flight")
            self._half_open_in_flight = True
            return True

    async def record_success(self) -> None:
        async with self._lock:
            self._failures = 0
            self._half_open_in_flight = False
            self._state = CircuitState.CLOSED

    async def abort_probe(self) -> None:
        """Release an in-flight HALF_OPEN probe slot without counting caller cancellation as a failure."""
        async with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_in_flight = False

    async def record_failure(self) -> None:
        async with self._lock:
            now = self._clock()
            self._half_open_in_flight = False
            if self._state is CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._failures = self.failure_threshold
                return
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = now


@dataclass(slots=True)
class RetryPolicy:
    """Full-jitter exponential backoff honoring Retry-After headers."""

    max_attempts: int = 3
    base_delay_s: float = 0.05
    max_delay_s: float = 1.0
    retryable_statuses: frozenset[int] = frozenset({429, 500, 502, 503, 504})
    rng: random.Random = field(default_factory=random.Random)

    def is_retryable(self, exc: BaseException) -> bool:
        if isinstance(exc, BackendHttpError):
            return exc.status in self.retryable_statuses
        return isinstance(exc, (TimeoutError, asyncio.TimeoutError, OSError))

    def compute_delay(self, attempt_index: int, exc: BaseException) -> float:
        if isinstance(exc, BackendHttpError) and exc.retry_after_s is not None:
            return min(self.max_delay_s, max(0.0, exc.retry_after_s))
        cap = min(self.max_delay_s, self.base_delay_s * (2**attempt_index))
        return self.rng.uniform(0.0, cap)


async def _cancel_and_drain(tasks: Iterable[asyncio.Task[Any]]) -> None:
    pending = [t for t in tasks if not t.done()]
    for task in pending:
        task.cancel()
    for task in tasks:
        if task.done() and not task.cancelled():
            # Retrieve exception so asyncio never logs "Task exception was never retrieved".
            _ = task.exception()
            continue
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


async def hedged_call(
    primary_fn: Callable[[], Awaitable[Any]],
    secondary_fn: Callable[[], Awaitable[Any]],
    hedge_delay_s: float = 0.05,
) -> tuple[Any, str]:
    """Run primary_fn; launch secondary_fn if primary exceeds hedge_delay_s.

    Returns (result, winner_label) where winner_label is 'primary' or 'secondary'.
    """
    primary_task = asyncio.create_task(primary_fn())
    secondary_task: asyncio.Task[Any] | None = None

    try:
        done, _ = await asyncio.wait({primary_task}, timeout=hedge_delay_s)
        if primary_task in done:
            try:
                return primary_task.result(), "primary"
            except Exception as primary_exc:
                secondary_task = asyncio.create_task(secondary_fn())
                try:
                    res = await secondary_task
                    return res, "secondary"
                except Exception:
                    raise primary_exc

        secondary_task = asyncio.create_task(secondary_fn())
        pending: set[asyncio.Task[Any]] = {primary_task, secondary_task}
        last_exc: BaseException | None = None

        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for finished in done:
                label = "primary" if finished is primary_task else "secondary"
                try:
                    res = finished.result()
                    await _cancel_and_drain(pending)
                    return res, label
                except BaseException as exc:
                    last_exc = exc

        assert last_exc is not None
        raise last_exc
    finally:
        to_drain = [t for t in (primary_task, secondary_task) if t is not None]
        await _cancel_and_drain(to_drain)


@dataclass(slots=True)
class BackendConfig:
    name: str
    url: str
    model: str
    timeout_s: float = 5.0
    failure_threshold: int = 3
    recovery_timeout_s: float = 10.0
    headers: dict[str, str] | None = None
    max_in_flight: int | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("backend name must be non-empty")
        parsed = urllib.parse.urlsplit(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"backend url must be http/https with host: {self.url!r}")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if self.recovery_timeout_s < 0:
            raise ValueError("recovery_timeout_s must be >= 0")
        if self.max_in_flight is not None and self.max_in_flight < 1:
            raise ValueError("max_in_flight must be >= 1 when provided")


def _parse_retry_after(headers: Any) -> float | None:
    retry_raw = headers.get("Retry-After") if headers else None
    if not retry_raw:
        return None
    cleaned = str(retry_raw).strip()
    if cleaned.replace(".", "", 1).isdigit():
        return float(cleaned)
    return None


def _extract_total_tokens(obj: dict[str, Any]) -> int | None:
    usage = obj.get("usage")
    if isinstance(usage, dict):
        total_tok = usage.get("total_tokens")
        if isinstance(total_tok, int) and not isinstance(total_tok, bool) and total_tok >= 0:
            return total_tok
    return None


def urllib_json_post(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Synchronous stdlib JSON POST helper executed in asyncio.to_thread."""
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        retry_after = _parse_retry_after(exc.headers)
        detail = exc.read().decode("utf-8", errors="replace")
        raise BackendHttpError(exc.code, f"HTTP {exc.code}: {detail[:180]}", retry_after_s=retry_after) from exc


def _stream_sse_sync(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None,
    timeout_s: float,
    cancel_event: threading.Event,
    queue: asyncio.Queue[tuple[str, Any]],
    loop: asyncio.AbstractEventLoop,
) -> None:
    """Read text/event-stream chunks synchronously in a worker thread and push to an asyncio.Queue."""
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        **(headers or {}),
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")

    def emit(kind: str, value: Any) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, value))
        except RuntimeError:
            pass

    data_lines: list[str] = []

    def dispatch_event() -> bool:
        """Parse one SSE event; return False after the terminal [DONE] event."""
        if not data_lines:
            return True
        data_str = "\n".join(data_lines)
        data_lines.clear()
        if data_str == "[DONE]":
            return False
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            # A malformed event should not tear down an otherwise healthy stream.
            emit("malformed", data_str)
            return True
        if isinstance(chunk, dict):
            emit("chunk", chunk)
        else:
            emit("malformed", data_str)
        return True

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                if cancel_event.is_set():
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if not dispatch_event():
                        break
                    continue
                if line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                value = line[5:]
                data_lines.append(value[1:] if value.startswith(" ") else value)
            else:
                dispatch_event()
    except urllib.error.HTTPError as exc:
        retry_after = _parse_retry_after(exc.headers)
        detail = exc.read().decode("utf-8", errors="replace")
        emit("error", BackendHttpError(exc.code, f"HTTP {exc.code}: {detail[:180]}", retry_after_s=retry_after))
    except BaseException as exc:
        if not cancel_event.is_set():
            emit("error", exc)
    finally:
        emit("done", None)


class AsyncLlmGuardClient:
    """High-concurrency asyncio LLM client combining rate limits, breakers, bulkheads, retries, hedging, and SSE."""

    def __init__(
        self,
        backends: Sequence[BackendConfig],
        limiter: DualRateLimiter | None = None,
        retry_policy: RetryPolicy | None = None,
        hedge_delay_s: float | None = None,
        transport: Callable[[BackendConfig, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not backends:
            raise ValueError("at least one backend is required")
        self.backends = list(backends)
        seen_names: set[str] = set()
        for b in self.backends:
            if b.name in seen_names:
                raise ValueError(f"duplicate backend name: {b.name!r}")
            seen_names.add(b.name)
        self.limiter = limiter
        self.retry_policy = retry_policy or RetryPolicy()
        self.hedge_delay_s = hedge_delay_s
        self._custom_transport = transport
        self._clock = clock
        self.breakers = {
            b.name: CircuitBreaker(
                name=b.name,
                failure_threshold=b.failure_threshold,
                recovery_timeout_s=b.recovery_timeout_s,
                clock=clock,
            )
            for b in self.backends
        }
        self._semaphores: dict[str, asyncio.Semaphore | None] = {
            b.name: asyncio.Semaphore(b.max_in_flight) if b.max_in_flight is not None else None
            for b in self.backends
        }
        self._in_flight: dict[str, int] = {b.name: 0 for b in self.backends}
        self._latency_ms_sum: dict[str, float] = {b.name: 0.0 for b in self.backends}
        self._latency_ms_count: dict[str, int] = {b.name: 0 for b in self.backends}
        self.metrics: dict[str, int] = defaultdict(int)

    async def __aenter__(self) -> AsyncLlmGuardClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Placeholder async lifecycle hook for callers using `async with`."""
        return None

    def get_circuit_states(self) -> dict[str, str]:
        """Return current circuit-breaker state per backend name."""
        now = self._clock()
        states: dict[str, str] = {}
        for b in self.backends:
            br = self.breakers[b.name]
            if br.state is CircuitState.OPEN and (now - br._opened_at) >= br.recovery_timeout_s:
                states[b.name] = CircuitState.HALF_OPEN.value
            else:
                states[b.name] = br.state.value
        return states

    def health_snapshot(self) -> dict[str, Any]:
        """Return JSON-serializable operational health and backend telemetry."""
        states = self.get_circuit_states()
        all_open = all(state == CircuitState.OPEN.value for state in states.values())
        return {
            "ok": not all_open,
            "circuits": states,
            "in_flight": dict(self._in_flight),
            "metrics": dict(self.metrics),
            "latency_ms_avg": {
                b.name: round(self._latency_ms_sum[b.name] / self._latency_ms_count[b.name], 3)
                if self._latency_ms_count[b.name] > 0
                else 0.0
                for b in self.backends
            },
        }

    def _build_headers(self, backend: BackendConfig, request_id: str | None) -> dict[str, str]:
        merged = dict(backend.headers or {})
        if request_id and not any(k.lower() == "x-request-id" for k in merged):
            merged["X-Request-ID"] = request_id
        return merged

    async def _default_transport(
        self,
        backend: BackendConfig,
        payload: dict[str, Any],
        request_id: str | None = None,
    ) -> dict[str, Any]:
        req_payload = {**payload, "model": payload.get("model", backend.model)}
        headers = self._build_headers(backend, request_id)
        return await asyncio.to_thread(
            urllib_json_post,
            backend.url,
            req_payload,
            headers,
            backend.timeout_s,
        )

    async def _acquire_bulkhead(self, backend: BackendConfig) -> None:
        sem = self._semaphores[backend.name]
        if sem is not None:
            await sem.acquire()
        self._in_flight[backend.name] += 1

    def _release_bulkhead(self, backend: BackendConfig) -> None:
        self._in_flight[backend.name] = max(0, self._in_flight[backend.name] - 1)
        sem = self._semaphores[backend.name]
        if sem is not None:
            sem.release()

    async def _call_backend_with_retry(
        self,
        backend: BackendConfig,
        payload: dict[str, Any],
        request_id: str | None = None,
    ) -> dict[str, Any]:
        breaker = self.breakers[backend.name]
        is_probe = await breaker.before_call()
        attempts = 1 if is_probe else self.retry_policy.max_attempts
        last_exc: BaseException | None = None

        for idx in range(attempts):
            self.metrics[f"backend_requests_total:{backend.name}"] += 1
            await self._acquire_bulkhead(backend)
            t0 = self._clock()
            try:
                coro = (
                    self._custom_transport(backend, payload)
                    if self._custom_transport is not None
                    else self._default_transport(backend, payload, request_id=request_id)
                )
                res = await asyncio.wait_for(coro, timeout=backend.timeout_s)
                await breaker.record_success()
                return res
            except asyncio.CancelledError:
                if is_probe:
                    await breaker.abort_probe()
                raise
            except BaseException as exc:
                last_exc = exc
                self.metrics[f"backend_errors_total:{backend.name}"] += 1
                if idx + 1 >= attempts or not self.retry_policy.is_retryable(exc):
                    await breaker.record_failure()
                    raise
                self.metrics["retries_total"] += 1
                delay = self.retry_policy.compute_delay(idx, exc)
                if delay > 0:
                    await asyncio.sleep(delay)
            finally:
                elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
                self._latency_ms_sum[backend.name] += elapsed_ms
                self._latency_ms_count[backend.name] += 1
                self._release_bulkhead(backend)

        assert last_exc is not None
        await breaker.record_failure()
        raise last_exc

    async def _refund_failed_reservation(self, estimated_tokens: int) -> None:
        if self.limiter is None or estimated_tokens <= 0:
            return
        await self.limiter.reconcile_tokens(estimated_tokens, 0)
        self.metrics["tokens_refunded_on_error_total"] += estimated_tokens

    async def chat_completion(
        self,
        payload: dict[str, Any],
        estimated_tokens: int = 500,
        bucket_timeout_s: float | None = 2.0,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        self.metrics["requests_total"] += 1
        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        if self.limiter is not None:
            try:
                await self.limiter.acquire(estimated_tokens, timeout_s=bucket_timeout_s)
            except BucketTimeoutError:
                self.metrics["rate_limited_total"] += 1
                raise

        try:
            hedged_fell_through = False
            if self.hedge_delay_s is not None and len(self.backends) >= 2:
                b0, b1 = self.backends[0], self.backends[1]
                try:
                    res, winner = await hedged_call(
                        lambda: self._call_backend_with_retry(b0, payload, request_id=req_id),
                        lambda: self._call_backend_with_retry(b1, payload, request_id=req_id),
                        hedge_delay_s=self.hedge_delay_s,
                    )
                    if winner == "secondary":
                        self.metrics["hedged_wins_secondary_total"] += 1
                    else:
                        self.metrics["hedged_wins_primary_total"] += 1
                    await self._reconcile_usage(estimated_tokens, res)
                    return res
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    if isinstance(exc, BackendHttpError) and not self.retry_policy.is_retryable(exc):
                        self.metrics["requests_failed_total"] += 1
                        raise
                    # Fall through to remaining backends beyond the first two if present.
                    remaining = self.backends[2:]
                    if not remaining:
                        self.metrics["requests_failed_total"] += 1
                        raise
                    candidates = remaining
                    hedged_fell_through = True
            else:
                candidates = self.backends

            errors: list[str] = []
            last_exc: BaseException | None = None
            failover_offset = 1 if hedged_fell_through else 0
            for idx, backend in enumerate(candidates):
                try:
                    res = await self._call_backend_with_retry(backend, payload, request_id=req_id)
                    if idx + failover_offset > 0:
                        self.metrics["failovers_total"] += 1
                    await self._reconcile_usage(estimated_tokens, res)
                    return res
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    last_exc = exc
                    errors.append(f"{backend.name}:{exc}")
                    if isinstance(exc, BackendHttpError) and not self.retry_policy.is_retryable(exc):
                        self.metrics["requests_failed_total"] += 1
                        raise

            self.metrics["requests_failed_total"] += 1
            raise GuardExhaustedError("; ".join(errors), last_exc=last_exc)
        except BaseException:
            await self._refund_failed_reservation(estimated_tokens)
            raise

    async def _open_sse_stream(
        self,
        backend: BackendConfig,
        payload: dict[str, Any],
        request_id: str,
    ) -> tuple[dict[str, Any] | None, asyncio.Queue[tuple[str, Any]], threading.Event, asyncio.Task[None]]:
        """Open SSE connection and wait for the first chunk (or immediate error) for pre-byte failover."""
        breaker = self.breakers[backend.name]
        is_probe = await breaker.before_call()
        attempts = 1 if is_probe else self.retry_policy.max_attempts
        req_payload = {**payload, "model": payload.get("model", backend.model), "stream": True}
        headers = self._build_headers(backend, request_id)
        loop = asyncio.get_running_loop()
        last_exc: BaseException | None = None

        for idx in range(attempts):
            self.metrics[f"backend_requests_total:{backend.name}"] += 1
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            cancel_event = threading.Event()
            t0 = self._clock()
            reader_task = asyncio.create_task(
                asyncio.to_thread(
                    _stream_sse_sync,
                    backend.url,
                    req_payload,
                    headers,
                    backend.timeout_s,
                    cancel_event,
                    queue,
                    loop,
                )
            )
            try:
                deadline = loop.time() + backend.timeout_s
                while True:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError()
                    kind, value = await asyncio.wait_for(queue.get(), timeout=remaining)
                    if kind == "malformed":
                        self.metrics["sse_malformed_events_total"] += 1
                        continue
                    if kind == "error":
                        raise value
                    break
                elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
                self._latency_ms_sum[backend.name] += elapsed_ms
                self._latency_ms_count[backend.name] += 1
                await breaker.record_success()
                first_chunk = value if kind == "chunk" else None
                return first_chunk, queue, cancel_event, reader_task
            except asyncio.CancelledError:
                elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
                self._latency_ms_sum[backend.name] += elapsed_ms
                self._latency_ms_count[backend.name] += 1
                cancel_event.set()
                await asyncio.gather(reader_task, return_exceptions=True)
                if is_probe:
                    await breaker.abort_probe()
                raise
            except BaseException as exc:
                elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
                self._latency_ms_sum[backend.name] += elapsed_ms
                self._latency_ms_count[backend.name] += 1
                cancel_event.set()
                await asyncio.gather(reader_task, return_exceptions=True)
                last_exc = exc
                self.metrics[f"backend_errors_total:{backend.name}"] += 1
                if idx + 1 >= attempts or not self.retry_policy.is_retryable(exc):
                    await breaker.record_failure()
                    raise
                self.metrics["retries_total"] += 1
                delay = self.retry_policy.compute_delay(idx, exc)
                if delay > 0:
                    await asyncio.sleep(delay)

        assert last_exc is not None
        await breaker.record_failure()
        raise last_exc

    async def stream_chat_completion(
        self,
        payload: dict[str, Any],
        estimated_tokens: int = 500,
        bucket_timeout_s: float | None = 2.0,
        request_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream SSE chunks with pre-first-byte failover, concurrency bulkheads, and post-stream TPM reconciliation."""
        self.metrics["requests_total"] += 1
        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        if self.limiter is not None:
            try:
                await self.limiter.acquire(estimated_tokens, timeout_s=bucket_timeout_s)
            except BucketTimeoutError:
                self.metrics["rate_limited_total"] += 1
                raise

        selected_backend: BackendConfig | None = None
        first_chunk: dict[str, Any] | None = None
        queue: asyncio.Queue[tuple[str, Any]] | None = None
        cancel_event: threading.Event | None = None
        reader_task: asyncio.Task[None] | None = None
        errors: list[str] = []
        last_exc: BaseException | None = None

        for idx, backend in enumerate(self.backends):
            await self._acquire_bulkhead(backend)
            try:
                first_chunk, queue, cancel_event, reader_task = await self._open_sse_stream(
                    backend, payload, req_id
                )
                selected_backend = backend
                if idx > 0:
                    self.metrics["failovers_total"] += 1
                break
            except asyncio.CancelledError:
                self._release_bulkhead(backend)
                await self._refund_failed_reservation(estimated_tokens)
                raise
            except BaseException as exc:
                self._release_bulkhead(backend)
                last_exc = exc
                errors.append(f"{backend.name}:{exc}")
                if isinstance(exc, BackendHttpError) and not self.retry_policy.is_retryable(exc):
                    self.metrics["requests_failed_total"] += 1
                    await self._refund_failed_reservation(estimated_tokens)
                    raise

        if selected_backend is None or queue is None or cancel_event is None or reader_task is None:
            self.metrics["requests_failed_total"] += 1
            await self._refund_failed_reservation(estimated_tokens)
            raise GuardExhaustedError("; ".join(errors), last_exc=last_exc)

        last_total_tokens: int | None = None
        yielded_chunks = 0
        stream_errored = False
        try:
            if first_chunk is not None:
                self.metrics["stream_chunks_total"] += 1
                yielded_chunks += 1
                tok = _extract_total_tokens(first_chunk)
                if tok is not None:
                    last_total_tokens = tok
                yield first_chunk

                while True:
                    kind, value = await asyncio.wait_for(queue.get(), timeout=selected_backend.timeout_s)
                    if kind == "done":
                        break
                    if kind == "error":
                        stream_errored = True
                        await self.breakers[selected_backend.name].record_failure()
                        self.metrics[f"backend_errors_total:{selected_backend.name}"] += 1
                        self.metrics["requests_failed_total"] += 1
                        raise value
                    if kind == "malformed":
                        self.metrics["sse_malformed_events_total"] += 1
                        continue
                    if kind == "chunk":
                        self.metrics["stream_chunks_total"] += 1
                        yielded_chunks += 1
                        tok = _extract_total_tokens(value)
                        if tok is not None:
                            last_total_tokens = tok
                        yield value
        except GeneratorExit:
            raise
        except BaseException:
            stream_errored = True
            raise
        finally:
            cancel_event.set()
            await asyncio.gather(reader_task, return_exceptions=True)
            self._release_bulkhead(selected_backend)
            if last_total_tokens is not None:
                self.metrics["tokens_actual_total"] += last_total_tokens
                if self.limiter is not None:
                    await self.limiter.reconcile_tokens(estimated_tokens, last_total_tokens)
            elif yielded_chunks == 0 or stream_errored:
                await self._refund_failed_reservation(estimated_tokens)

    async def _reconcile_usage(self, estimated_tokens: int, response: dict[str, Any]) -> None:
        total_tok = _extract_total_tokens(response)
        if total_tok is not None:
            self.metrics["tokens_actual_total"] += total_tok
            if self.limiter is not None:
                await self.limiter.reconcile_tokens(estimated_tokens, total_tok)

    def render_prometheus(self) -> str:
        counter_defs = [
            ("requests_total", "Total chat completion calls"),
            ("retries_total", "Total backend retry attempts"),
            ("failovers_total", "Total successful failovers to backup backends"),
            ("hedged_wins_primary_total", "Total hedged calls won by primary backend"),
            ("hedged_wins_secondary_total", "Total hedged calls won by secondary backend"),
            ("rate_limited_total", "Total calls rejected by local rate limiter"),
            ("requests_failed_total", "Total calls failing across all backends"),
            ("stream_chunks_total", "Total SSE chunks yielded"),
            ("tokens_actual_total", "Total actual tokens reported by upstream usage"),
            ("tokens_refunded_on_error_total", "Total reserved tokens refunded after failed calls"),
            ("sse_malformed_events_total", "Total malformed or non-object SSE events discarded"),
        ]
        lines: list[str] = []
        for key, help_text in counter_defs:
            metric = f"llm_guard_{key}"
            lines.append(f"# HELP {metric} {help_text}")
            lines.append(f"# TYPE {metric} counter")
            lines.append(f"{metric} {self.metrics[key]}")

        lines.extend(
            [
                "# HELP llm_guard_backend_requests_total Requests attempted per backend",
                "# TYPE llm_guard_backend_requests_total counter",
            ]
        )
        for b in self.backends:
            lines.append(
                f'llm_guard_backend_requests_total{{backend="{b.name}"}} {self.metrics[f"backend_requests_total:{b.name}"]}'
            )

        lines.extend(
            [
                "# HELP llm_guard_backend_errors_total Request errors per backend",
                "# TYPE llm_guard_backend_errors_total counter",
            ]
        )
        for b in self.backends:
            lines.append(
                f'llm_guard_backend_errors_total{{backend="{b.name}"}} {self.metrics[f"backend_errors_total:{b.name}"]}'
            )

        lines.extend(
            [
                "# HELP llm_guard_backend_in_flight Currently active in-flight calls per backend",
                "# TYPE llm_guard_backend_in_flight gauge",
            ]
        )
        for b in self.backends:
            lines.append(f'llm_guard_backend_in_flight{{backend="{b.name}"}} {self._in_flight[b.name]}')

        lines.extend(
            [
                "# HELP llm_guard_backend_circuit_open Whether the backend circuit breaker is OPEN (1) or not (0)",
                "# TYPE llm_guard_backend_circuit_open gauge",
            ]
        )
        circuit_states = self.get_circuit_states()
        for b in self.backends:
            is_open = 1 if circuit_states[b.name] == CircuitState.OPEN.value else 0
            lines.append(f'llm_guard_backend_circuit_open{{backend="{b.name}"}} {is_open}')

        lines.extend(
            [
                "# HELP llm_guard_backend_latency_ms_sum Cumulative backend request latency in milliseconds",
                "# TYPE llm_guard_backend_latency_ms_sum counter",
            ]
        )
        for b in self.backends:
            lines.append(
                f'llm_guard_backend_latency_ms_sum{{backend="{b.name}"}} {self._latency_ms_sum[b.name]:.3f}'
            )

        lines.extend(
            [
                "# HELP llm_guard_backend_latency_ms_count Total completed latency observations per backend",
                "# TYPE llm_guard_backend_latency_ms_count counter",
            ]
        )
        for b in self.backends:
            lines.append(
                f'llm_guard_backend_latency_ms_count{{backend="{b.name}"}} {self._latency_ms_count[b.name]}'
            )
        return "\n".join(lines) + "\n"
