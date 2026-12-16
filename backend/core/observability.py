"""Structured JSON logging with a per-request ID.

Every log line emitted while handling a request carries `request_id`, which is
taken from the caller's X-Request-ID header (if well-formed) or generated, and
echoed back in the response's X-Request-ID header so clients can quote it.
"""
import logging
import re
import time
import uuid

import structlog

_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

logger = structlog.get_logger()


def configure_logging(level: str = "INFO") -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        cache_logger_on_first_use=True,
    )


class RequestContextMiddleware:
    """Pure ASGI middleware (not BaseHTTPMiddleware) so the completion log
    is written after a streamed response body has finished, not when headers go out."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _VALID_ID.match(incoming) else uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id, method=scope["method"], path=scope["path"])

        status = {"code": 500}
        start = time.perf_counter()

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message["headers"] = list(message.get("headers") or []) + [(b"x-request-id", request_id.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            logger.info("request_completed", status=status["code"], duration_ms=int((time.perf_counter() - start) * 1000))
            structlog.contextvars.clear_contextvars()
