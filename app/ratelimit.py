"""Per-caller rate limits (slowapi, in memory: the service runs one worker).

The key is the caller's API key (hashed, never stored raw), else the reviewer key, else the client
address (Uvicorn runs with --proxy-headers, so behind Render it is the real client). Limits come
from settings and can be changed without code changes:

- RATE_LIMIT_REQUESTS (default 10/minute) on POST /requests: each request costs model quota;
- RATE_LIMIT_LOGIN (default 10/minute) on POST /review/login, per address: no key guessing;
- RATE_LIMIT_DEMO (default 6/minute) per address on starting or answering a public demo run;
- RATE_LIMIT_DEFAULT (default 120/minute) on every other route except health probes and static.
"""

import hmac
from collections.abc import Callable
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.log import request_id_var
from app.settings import Settings

_limits = {
    "requests": "10/minute",
    "login": "10/minute",
    "default": "120/minute",
    "demo": "6/minute",
}


def _hash(value: str) -> str:
    return hmac.new(b"busyai-rate", value.encode(), "sha256").hexdigest()[:16]


def caller_key(request: Request) -> str:
    if key := request.headers.get("x-api-key"):
        return f"api:{_hash(key)}"
    if key := request.headers.get("x-reviewer-key") or request.cookies.get("busyai_reviewer"):
        return f"reviewer:{_hash(key)}"
    return f"ip:{get_remote_address(request)}"


def address_key(request: Request) -> str:
    return f"ip:{get_remote_address(request)}"


limiter = Limiter(
    key_func=caller_key,
    default_limits=[lambda: _limits["default"]],
    headers_enabled=True,
)

requests_limit = limiter.limit(lambda: _limits["requests"])
login_limit = limiter.limit(lambda: _limits["login"], key_func=address_key)
# The public demo is keyed by address: visitors have no key.
demo_limit = limiter.limit(lambda: _limits["demo"], key_func=address_key)
demo_poll_limit = limiter.limit("240/minute", key_func=address_key)


def exempt[F: Callable[..., Any]](fn: F) -> F:
    """Typed wrapper for limiter.exempt (slowapi's decorator is untyped)."""
    limiter.exempt(fn)  # type: ignore[no-untyped-call]
    return fn


def configure(settings: Settings) -> Limiter:
    """Apply the settings and start from empty counters (one app per test gets a clean slate)."""
    _limits.update(
        requests=settings.rate_limit_requests,
        login=settings.rate_limit_login,
        default=settings.rate_limit_default,
        demo=settings.rate_limit_demo,
    )
    limiter.enabled = settings.rate_limit_enabled
    limiter.reset()
    return limiter


def rate_limited(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, RateLimitExceeded)
    response: Response = JSONResponse(
        status_code=429,
        content={
            "error": {
                "code": "rate_limited",
                "message": f"Too many requests: the limit is {exc.detail}. Try again shortly.",
                "request_id": request_id_var.get(),
            }
        },
    )
    view_limit = getattr(request.state, "view_rate_limit", None)
    if view_limit is not None:
        response = limiter._inject_headers(response, view_limit)
    return response
