"""Liveness and readiness probes.

- `/healthz`: the process is up. Never touches dependencies, so Render does not restart a healthy
  container just because Neon is waking up.
- `/readyz`: dependencies are reachable. Returns 503 when a configured dependency fails, so Render
  holds traffic until the database answers.
"""

import os
import time
from typing import Literal

import psycopg
from fastapi import APIRouter, Response, status
from psycopg_pool import PoolTimeout
from pydantic import BaseModel

from app import __version__
from app.api.deps import SettingsDep
from app.db import pool
from app.ratelimit import exempt
from app.settings import Settings

router = APIRouter(tags=["health"])

CheckStatus = Literal["ok", "fail", "not_configured"]


class Check(BaseModel):
    status: CheckStatus
    latency_ms: float | None = None
    detail: str | None = None


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    commit: str | None = None


def build_commit() -> str | None:
    """The git commit of this build: Render sets RENDER_GIT_COMMIT, CI images set GIT_SHA."""
    return os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_SHA") or None


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    version: str
    checks: dict[str, Check]
    model_chain: list[str]


# Probes are never rate limited: Render polls them, and a 429 would fail a deploy.
@router.get("/healthz", response_model=Health)
@exempt
async def healthz() -> Health:
    return Health(status="ok", version=__version__, commit=build_commit())


def check_database(settings: Settings) -> tuple[Check, Check]:
    """Returns (database, knowledge_base) checks from a single round trip."""
    if settings.database_url is None or not pool.pool_is_open():
        missing = Check(status="not_configured", detail="DATABASE_URL is not set")
        return missing, Check(status="not_configured", detail="No database")
    started = time.perf_counter()
    try:
        row = pool.run(
            lambda conn: conn.execute(
                "SELECT CASE WHEN to_regclass('kb_chunks') IS NULL THEN -1 "
                "ELSE (SELECT count(*) FROM kb_chunks) END AS n"
            ).fetchone()
        )
    except (psycopg.Error, PoolTimeout) as exc:
        # Report the error class only: driver messages can echo the host or user name.
        failed = Check(status="fail", detail=type(exc).__name__)
        return failed, Check(status="not_configured", detail="Database unreachable")
    db = Check(status="ok", latency_ms=round((time.perf_counter() - started) * 1000, 1))
    n = int(row["n"]) if row else -1
    if n <= 0:
        kb = Check(status="not_configured", detail="No chunks indexed; run ingest")
    else:
        kb = Check(status="ok", detail=f"{n} chunks indexed")
    return db, kb


def check_models(settings: Settings) -> Check:
    if settings.configured_models:
        return Check(
            status="ok", detail=f"{len(settings.configured_models)} provider(s) configured"
        )
    return Check(status="not_configured", detail="No model API key is set")


@router.get("/readyz", response_model=Readiness)
@exempt
def readyz(response: Response, settings: SettingsDep) -> Readiness:
    db, kb = check_database(settings)
    checks = {"database": db, "knowledge_base": kb, "models": check_models(settings)}
    # Missing configuration is reported but only a configured dependency that fails is "not ready".
    ready = all(check.status != "fail" for check in checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Readiness(
        status="ready" if ready else "not_ready",
        version=__version__,
        checks=checks,
        model_chain=settings.configured_models,
    )
