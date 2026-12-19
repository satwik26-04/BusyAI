"""FastAPI application factory."""

import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIASGIMiddleware

from app import __version__, ratelimit
from app.api import admin, approvals, health, internal, requests
from app.db import pool
from app.db.migrate import upgrade_to_head
from app.graph import runtime
from app.log import configure_logging, request_id_var
from app.rag.embeddings import get_embedder
from app.settings import Settings, get_settings
from app.web import demo, review
from app.web import routes as web

logger = logging.getLogger("app.request")

STATIC_DIR = Path(__file__).parent / "web" / "static"
REQUEST_ID_HEADER = "X-Request-ID"


def _startup(settings: Settings) -> None:
    if settings.database_url is not None:
        if settings.run_migrations:
            try:
                upgrade_to_head(settings.database_url.get_secret_value())
            except Exception:
                # Keep serving: /readyz reports the database as failing until it recovers.
                logger.exception("database migrations failed at start-up")
        pool.open_pool(settings)
        try:
            service = runtime.init_service(settings)
        except Exception:
            logger.exception("agent service could not start; /requests will return 503")
        else:
            # Finish runs that a crash or restart left half-done, without blocking start-up.
            threading.Thread(target=_recover, args=(service,), daemon=True, name="recover").start()
    if settings.preload_embeddings:
        get_embedder(settings)


def _recover(service: "runtime.AgentService") -> None:
    try:
        resumed = service.recover()
        if resumed:
            logger.info("recovered runs", extra={"runs": resumed})
    except Exception:
        logger.exception("run recovery failed")


API_DESCRIPTION = """
BusyAI reads a free-text purchase request, plans, retrieves company policy, calls tools
(currency, budget, vendor risk), drafts a cited decision, verifies it, and either finishes or
pauses for a human reviewer.

- **Project documentation:** [/docs](/docs)
- **Live demo (no key needed):** [/demo](/demo)
- **Reviewer queue:** [/review](/review)

**Authentication.** `POST /requests` and `GET /requests/{run_id}` need `X-API-Key`.
The approvals endpoints need `X-Reviewer-Key`. Admin endpoints need `X-Admin-Key`.

**Errors.** Validation and HTTP errors use FastAPI's `{"detail": ...}`. Rate limits (`429`, with
`Retry-After`) and unexpected failures use `{"error": {"code", "message", "request_id"}}`.
Every response carries `X-Request-ID`, which is also the Langfuse trace id.
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await run_in_threadpool(_startup, settings)
        try:
            yield
        finally:
            runtime.reset_service()
            await run_in_threadpool(pool.close_pool)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        summary="Turns a free-text business request into a validated JSON decision.",
        description=API_DESCRIPTION,
        lifespan=lifespan,
        # /docs is the project documentation page; the interactive reference lives here.
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )
    app.dependency_overrides[get_settings] = lambda: settings
    # Added before the request-context middleware, so that one stays outermost and a 429 still
    # carries a request id.
    app.state.limiter = ratelimit.configure(settings)
    app.add_exception_handler(RateLimitExceeded, ratelimit.rate_limited)
    app.add_middleware(SlowAPIASGIMiddleware)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Accept a caller-supplied id only if it is short and printable; otherwise mint one.
        incoming = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = incoming if 0 < len(incoming) <= 64 and incoming.isprintable() else None
        request_id = request_id or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # Never leak a stack trace to the client; the full trace goes to the log.
            logger.exception("unhandled error", extra={"path": request.url.path})
            response = JSONResponse(
                status_code=500,
                content={
                    "error": {
                        "code": "internal_error",
                        "message": "Something went wrong. Quote the request id if you report it.",
                        "request_id": request_id,
                    }
                },
            )
        finally:
            request_id_var.reset(token)
        response.headers[REQUEST_ID_HEADER] = request_id
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return response

    app.include_router(health.router)
    app.include_router(admin.router)
    app.include_router(internal.router)
    app.include_router(requests.router)
    app.include_router(approvals.router)
    app.include_router(web.router)
    app.include_router(review.router)
    app.include_router(demo.router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
