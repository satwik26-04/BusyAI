"""Liveness and readiness probes.

- `/healthz`: the process is up. Never touches dependencies, so Render does not restart a healthy
  container just because Neon is waking up.
- `/readyz`: dependencies are reachable. Returns 503 when a required check fails, so Render holds
  traffic until the database answers.
"""

import asyncio
import time
from typing import Annotated, Literal

import psycopg
from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel

from app import __version__
from app.settings import Settings, get_settings

router = APIRouter(tags=["health"])

CheckStatus = Literal["ok", "fail", "not_configured"]


class Check(BaseModel):
    status: CheckStatus
    latency_ms: float | None = None
    detail: str | None = None


class Health(BaseModel):
    status: Literal["ok"]
    version: str


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    version: str
    checks: dict[str, Check]
    model_chain: list[str]


@router.get("/healthz", response_model=Health)
async def healthz() -> Health:
    return Health(status="ok", version=__version__)


async def check_database(settings: Settings) -> Check:
    if settings.database_url is None:
        return Check(status="not_configured", detail="DATABASE_URL is not set")
    started = time.perf_counter()
    try:
        async with asyncio.timeout(settings.db_connect_timeout_s):
            conn = await psycopg.AsyncConnection.connect(
                settings.database_url.get_secret_value(),
                connect_timeout=int(settings.db_connect_timeout_s),
            )
            async with conn:
                await conn.execute("SELECT 1")
    except (TimeoutError, psycopg.Error) as exc:
        # Report the error class only: driver messages can echo the host or user name.
        return Check(status="fail", detail=type(exc).__name__)
    return Check(status="ok", latency_ms=round((time.perf_counter() - started) * 1000, 1))


def check_models(settings: Settings) -> Check:
    if settings.configured_models:
        return Check(
            status="ok", detail=f"{len(settings.configured_models)} provider(s) configured"
        )
    return Check(status="not_configured", detail="No model API key is set")


@router.get("/readyz", response_model=Readiness)
async def readyz(
    response: Response, settings: Annotated[Settings, Depends(get_settings)]
) -> Readiness:
    checks = {
        "database": await check_database(settings),
        "models": check_models(settings),
    }
    # In milestone 1 nothing is required yet, so "not_configured" still counts as ready;
    # only a configured dependency that fails makes the service not ready.
    ready = all(check.status != "fail" for check in checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Readiness(
        status="ready" if ready else "not_ready",
        version=__version__,
        checks=checks,
        model_chain=settings.configured_models,
    )
