"""
Request-ID middleware + structured log filter.

What this adds
──────────────
1. Every incoming request gets a short UUID (`request_id = uuid4().hex[:8]`).
2. The ID is stored in `request.state.request_id` so route handlers can read it.
3. A `RequestIDFilter` injects the ID into every log record generated during
   that request's lifetime, so all log lines for one request are grouped by ID.
4. `X-Request-ID` is added to the response headers so clients (and load
   balancers) can correlate their logs with the gateway's logs.

Why this matters
────────────────
In production you typically have many concurrent requests.  Without a request
ID, log lines from different requests are interleaved and impossible to trace.
With a request ID, you can grep/filter your log aggregator (Datadog, Loki,
CloudWatch) for a single request's full journey.

This is the first step toward distributed tracing (OpenTelemetry would be the
next step, propagating the same ID into the LLM provider calls).

Log format with request_id
──────────────────────────
  2026-11-26 09:55:12 INFO  [a1b2c3d4] app.api.routes.chat – cache=MISS tier=fast ...
"""

import logging
import uuid
from contextvars import ContextVar

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

# ContextVar allows per-coroutine storage without threading issues
_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def get_request_id() -> str:
    """Return the current request ID (callable from any coroutine in this request)."""
    return _request_id_ctx.get()


class RequestIDFilter(logging.Filter):
    """
    Logging filter that injects `request_id` into every LogRecord.

    Install on the root logger (or any handler) once at startup.
    """
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id_ctx.get("-")
        return True


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Starlette/FastAPI middleware that:
      1. Generates a short request ID for each request.
      2. Sets it in the ContextVar so the logging filter can read it.
      3. Adds X-Request-ID to the response.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = uuid.uuid4().hex[:8]
        token = _request_id_ctx.set(request_id)
        request.state.request_id = request_id

        try:
            response: Response = await call_next(request)
        finally:
            _request_id_ctx.reset(token)

        response.headers["X-Request-ID"] = request_id
        return response
