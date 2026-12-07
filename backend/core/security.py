"""API-key authentication and per-client rate limiting (FastAPI dependencies)."""
import hashlib
import hmac
import threading
import time
from typing import Callable, Dict, Optional, Tuple

import structlog
from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from backend.core.config import settings

logger = structlog.get_logger()

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(request: Request, api_key: str = Security(_api_key_header)) -> str:
    """Returns the caller's identity for rate limiting.

    With API_KEYS unset, auth is disabled and callers are identified by IP.
    """
    keys = settings.api_keys
    if not keys:
        return f"ip:{request.client.host if request.client else 'unknown'}"
    # Constant-time comparison against every configured key.
    if api_key and any(hmac.compare_digest(api_key, k) for k in keys):
        # A short hash identifies the key in logs and limits without exposing it.
        return "key:" + hashlib.sha256(api_key.encode()).hexdigest()[:12]
    raise HTTPException(status_code=401, detail="Missing or invalid API key", headers={"WWW-Authenticate": "X-API-Key"})


class FixedWindowRateLimiter:
    """At most `limit` hits per `window_s` per key.

    With a KVStore (STATE_BACKEND=aws -> DynamoDB atomic counters with TTL)
    the limit is shared by every instance. Without one, counts are kept in
    this process: fine for a single local server, but N instances would
    allow up to N x limit.
    """

    def __init__(self, clock: Callable[[], float] = time.time, kv=None):
        self._clock = clock
        self._kv = kv
        self._lock = threading.Lock()
        self._counts: Dict[Tuple[str, int], int] = {}

    def _incr_local(self, key: str, window: int) -> int:
        with self._lock:
            if len(self._counts) > 10_000:  # drop expired windows
                self._counts = {k: v for k, v in self._counts.items() if k[1] >= window}
            count = self._counts.get((key, window), 0) + 1
            self._counts[(key, window)] = count
            return count

    def hit(self, key: str, limit: int, window_s: int = 60) -> Tuple[bool, int]:
        """Records one request. Returns (allowed, seconds until the window resets)."""
        now = self._clock()
        window = int(now // window_s)
        retry_after = int(window_s - (now % window_s)) or 1
        if self._kv is not None:
            count = self._kv.incr(f"ratelimit#{key}#{window}", ttl_s=2 * window_s)
        else:
            count = self._incr_local(key, window)
        return count <= limit, retry_after


def _default_limiter() -> FixedWindowRateLimiter:
    if settings.STATE_BACKEND == "aws":
        from backend.core.storage import get_kv_store

        return FixedWindowRateLimiter(kv=get_kv_store())
    return FixedWindowRateLimiter()


limiter: Optional[FixedWindowRateLimiter] = None


def rate_limited(group: str, limit_setting: str):
    """Dependency factory: authenticate, then count the request against `group`."""

    def dependency(principal: str = Depends(require_api_key)) -> str:
        global limiter
        if limiter is None:
            limiter = _default_limiter()
        limit = getattr(settings, limit_setting)
        allowed, retry_after = limiter.hit(f"{group}:{principal}", limit)
        if not allowed:
            logger.warning("rate_limited", group=group, principal=principal, limit_per_min=limit)
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded: {limit} {group} requests per minute",
                headers={"Retry-After": str(retry_after)},
            )
        return principal

    return dependency
