"""Zero-dependency HTTP + SSE OpenAI-compatible proxy server backed by AsyncLlmGuardClient."""

from __future__ import annotations

import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue as thread_queue
import threading
from typing import Any
import uuid

from .async_guard import (
    AsyncLlmGuardClient,
    BackendConfig,
    BackendHttpError,
    BucketTimeoutError,
    DualRateLimiter,
    GuardExhaustedError,
    RetryPolicy,
)

MAX_REQUEST_BYTES = 1024 * 1024

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def _sanitize_request_id(raw: str | None) -> str:
    if raw:
        cleaned = "".join(ch for ch in raw if 32 <= ord(ch) <= 126).strip()[:128]
        if cleaned:
            return cleaned
    return f"req-{uuid.uuid4().hex[:12]}"


class GuardProxyServer:
    """Thread-safe local HTTP/SSE gateway driving AsyncLlmGuardClient on a background event loop."""

    def __init__(
        self,
        client: AsyncLlmGuardClient,
        host: str = "127.0.0.1",
        port: int = 0,
        max_request_bytes: int = MAX_REQUEST_BYTES,
    ) -> None:
        self.client = client
        self.max_request_bytes = max_request_bytes
        self._loop = asyncio.new_event_loop()
        self._loop_ready = threading.Event()
        self._loop_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._loop_thread.start()
        self._loop_ready.wait(timeout=5.0)

        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send_json(
                self,
                status: int,
                payload: dict[str, Any],
                extra_headers: dict[str, str] | None = None,
                close: bool = False,
                head_only: bool = False,
            ) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                for k, v in SECURITY_HEADERS.items():
                    self.send_header(k, v)
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)

            def _serve_get_or_head(self, head_only: bool) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/healthz":
                    snap = proxy.client.health_snapshot()
                    self._send_json(200 if snap["ok"] else 503, snap, head_only=head_only)
                    return
                if path == "/metrics":
                    text = proxy.client.render_prometheus().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(text)))
                    for k, v in SECURITY_HEADERS.items():
                        self.send_header(k, v)
                    self.end_headers()
                    if not head_only:
                        self.wfile.write(text)
                    return
                if path == "/v1/models":
                    models_payload = {
                        "object": "list",
                        "data": [
                            {"id": b.model, "object": "model", "owned_by": b.name}
                            for b in proxy.client.backends
                        ],
                    }
                    self._send_json(200, models_payload, head_only=head_only)
                    return
                if path == "/v1/chat/completions":
                    self._send_json(
                        405,
                        {"error": "method_not_allowed"},
                        extra_headers={"Allow": "POST"},
                        head_only=head_only,
                    )
                    return
                self._send_json(404, {"error": "not_found"}, head_only=head_only)

            def do_GET(self) -> None:
                self._serve_get_or_head(head_only=False)

            def do_HEAD(self) -> None:
                self._serve_get_or_head(head_only=True)

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in {"/healthz", "/metrics", "/v1/models"}:
                    self._send_json(
                        405,
                        {"error": "method_not_allowed"},
                        extra_headers={"Allow": "GET, HEAD"},
                    )
                    return
                if path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not_found"})
                    return

                te = self.headers.get("Transfer-Encoding", "")
                if te:
                    # Drain bounded chunked bodies before replying so clients can
                    # finish their upload instead of seeing a connection reset.
                    drained = 0
                    try:
                        while True:
                            size_line = self.rfile.readline(128)
                            if not size_line:
                                break
                            size_text = size_line.split(b";", 1)[0].strip()
                            size = int(size_text, 16)
                            if size == 0:
                                while True:
                                    trailer = self.rfile.readline(8192)
                                    if trailer in {b"", b"\r\n", b"\n"}:
                                        break
                                break
                            if size > proxy.max_request_bytes - drained:
                                break
                            if len(self.rfile.read(size)) != size or self.rfile.read(2) not in {b"\r\n", b"\n"}:
                                break
                            drained += size
                    except (OSError, ValueError):
                        pass
                    self._send_json(400, {"error": "chunked transfer encoding is not supported"}, close=True)
                    return

                raw_len = self.headers.get("Content-Length")
                if raw_len is None or not raw_len.strip().isdigit():
                    self._send_json(400, {"error": "valid Content-Length header is required"}, close=True)
                    return
                length = int(raw_len.strip())
                if length > proxy.max_request_bytes:
                    if length <= 65536:
                        _ = self.rfile.read(length)
                    self._send_json(413, {"error": "request body exceeds max bytes"}, close=True)
                    return

                raw_body = self.rfile.read(length)
                if len(raw_body) != length:
                    self._send_json(400, {"error": "truncated request body"}, close=True)
                    return
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"error": "invalid JSON body"})
                    return

                msgs = payload.get("messages") if isinstance(payload, dict) else None
                if (
                    not isinstance(payload, dict)
                    or not isinstance(msgs, list)
                    or len(msgs) == 0
                    or not all(isinstance(m, dict) for m in msgs)
                ):
                    self._send_json(
                        400,
                        {"error": "payload must be a JSON object with a non-empty list of message objects"},
                    )
                    return

                req_id = _sanitize_request_id(self.headers.get("X-Request-ID"))
                est_tokens = payload.get("max_tokens")
                estimated_tokens = (
                    est_tokens
                    if isinstance(est_tokens, int) and not isinstance(est_tokens, bool) and est_tokens > 0
                    else 500
                )
                want_stream = payload.get("stream") is True

                if want_stream:
                    self._handle_sse(payload, estimated_tokens, req_id)
                    return

                fut = asyncio.run_coroutine_threadsafe(
                    proxy.client.chat_completion(payload, estimated_tokens=estimated_tokens, request_id=req_id),
                    proxy._loop,
                )
                try:
                    result = fut.result(timeout=60.0)
                    self._send_json(200, result, extra_headers={"X-Request-ID": req_id})
                except BucketTimeoutError as exc:
                    self._send_json(429, {"error": str(exc)}, extra_headers={"Retry-After": "1", "X-Request-ID": req_id})
                except BackendHttpError as exc:
                    extra = {"X-Request-ID": req_id}
                    if exc.retry_after_s is not None:
                        extra["Retry-After"] = str(int(max(1, round(exc.retry_after_s))))
                    self._send_json(exc.status, {"error": str(exc)}, extra_headers=extra)
                except GuardExhaustedError as exc:
                    extra = {"X-Request-ID": req_id}
                    if isinstance(exc.last_exc, BackendHttpError) and exc.last_exc.retry_after_s is not None:
                        extra["Retry-After"] = str(int(max(1, round(exc.last_exc.retry_after_s))))
                    self._send_json(502, {"error": str(exc)}, extra_headers=extra)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)}, extra_headers={"X-Request-ID": req_id})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)}, extra_headers={"X-Request-ID": req_id})

            def _handle_sse(self, payload: dict[str, Any], estimated_tokens: int, req_id: str) -> None:
                out_q: thread_queue.SimpleQueue[tuple[str, Any]] = thread_queue.SimpleQueue()

                async def _pump() -> None:
                    gen = proxy.client.stream_chat_completion(
                        payload, estimated_tokens=estimated_tokens, request_id=req_id
                    )
                    try:
                        async for item in gen:
                            out_q.put(("chunk", item))
                        out_q.put(("done", None))
                    except Exception as exc:
                        out_q.put(("error", exc))
                    finally:
                        await gen.aclose()

                pump_fut = asyncio.run_coroutine_threadsafe(_pump(), proxy._loop)
                try:
                    kind, first = out_q.get(timeout=60.0)
                except Exception as exc:
                    pump_fut.cancel()
                    self._send_json(504, {"error": f"stream timeout: {exc}"}, extra_headers={"X-Request-ID": req_id})
                    return

                if kind == "error":
                    err = first
                    if isinstance(err, BucketTimeoutError):
                        self._send_json(429, {"error": str(err)}, extra_headers={"Retry-After": "1", "X-Request-ID": req_id})
                    elif isinstance(err, BackendHttpError):
                        extra = {"X-Request-ID": req_id}
                        if err.retry_after_s is not None:
                            extra["Retry-After"] = str(int(max(1, round(err.retry_after_s))))
                        self._send_json(err.status, {"error": str(err)}, extra_headers=extra)
                    elif isinstance(err, GuardExhaustedError):
                        extra = {"X-Request-ID": req_id}
                        if isinstance(err.last_exc, BackendHttpError) and err.last_exc.retry_after_s is not None:
                            extra["Retry-After"] = str(int(max(1, round(err.last_exc.retry_after_s))))
                        self._send_json(502, {"error": str(err)}, extra_headers=extra)
                    elif isinstance(err, ValueError):
                        self._send_json(400, {"error": str(err)}, extra_headers={"X-Request-ID": req_id})
                    else:
                        self._send_json(502, {"error": str(err)}, extra_headers={"X-Request-ID": req_id})
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Request-ID", req_id)
                for k, v in SECURITY_HEADERS.items():
                    self.send_header(k, v)
                self.end_headers()

                try:
                    if kind == "chunk":
                        self.wfile.write(f"data: {json.dumps(first)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        while True:
                            next_kind, val = out_q.get(timeout=60.0)
                            if next_kind == "done":
                                break
                            if next_kind == "error":
                                self.wfile.write(f"data: {json.dumps({'error': str(val)})}\n\n".encode("utf-8"))
                                self.wfile.flush()
                                self.close_connection = True
                                return
                            self.wfile.write(f"data: {json.dumps(val)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pump_fut.cancel()
                finally:
                    if not pump_fut.done():
                        pump_fut.cancel()
                self.close_connection = True

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self.port = self._httpd.server_address[1]
        self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop_ready.set()
        self._loop.run_forever()

    def start(self) -> int:
        """Start serving HTTP requests in a background thread and return the bound port."""
        self._http_thread.start()
        return self.port

    def close(self) -> None:
        """Shut down HTTP server and background asyncio event loop cleanly."""
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self.client.aclose(), self._loop).result(timeout=2.0)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._loop_thread.join(timeout=2.0)
        if not self._loop.is_closed():
            self._loop.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local OpenAI-compatible AsyncLlmGuardClient HTTP proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--primary-url", required=True)
    parser.add_argument("--primary-model", default="llama-3.3-70b")
    parser.add_argument("--fallback-url", default="")
    parser.add_argument("--fallback-model", default="gpt-4o-mini")
    parser.add_argument("--rpm", type=float, default=600.0)
    parser.add_argument("--tpm", type=float, default=120_000.0)
    args = parser.parse_args()

    backends = [BackendConfig(name="primary", url=args.primary_url, model=args.primary_model)]
    if args.fallback_url:
        backends.append(BackendConfig(name="fallback", url=args.fallback_url, model=args.fallback_model))

    client = AsyncLlmGuardClient(
        backends=backends,
        limiter=DualRateLimiter(rpm=args.rpm, tpm=args.tpm),
        retry_policy=RetryPolicy(),
    )
    server = GuardProxyServer(client, host=args.host, port=args.port)
    port = server.start()
    print(f"python-async-llm-guard proxy listening on http://{args.host}:{port}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()
