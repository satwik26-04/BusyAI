"""Public live demo: try the real agent from the browser, then play the reviewer.

Safe to leave open on a public site:
- no key ever reaches the browser; the server runs the request under the label "demo";
- per-visitor rate limits plus a daily cap protect the free model quotas;
- demo runs never create purchase orders and never appear in the real reviewer queue;
- a visitor can only answer demo runs, and only through these endpoints.
"""

import contextlib
import threading
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ValidationError

from app import ratelimit
from app.api.approvals import ALLOWED, ApprovalAction
from app.api.deps import SettingsDep
from app.graph.runtime import get_service
from app.graph.service import AgentService, RunNotPendingError, RunRecord
from app.web.routes import templates
from app.web.scenarios import SCENARIOS

router = APIRouter(prefix="/demo", include_in_schema=False)

DEMO_LABEL = "demo"
DEMO_REQUESTER = "Demo visitor"
DEMO_REVIEWER = "Demo reviewer"


class _DailyCap:
    """Counts demo runs per UTC day in memory (the service runs one worker)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._day = ""
        self._count = 0

    def take(self, limit: int) -> bool:
        today = datetime.now(UTC).date().isoformat()
        with self._lock:
            if today != self._day:
                self._day, self._count = today, 0
            if self._count >= limit:
                return False
            self._count += 1
            return True

    def used(self) -> int:
        with self._lock:
            return self._count if self._day == datetime.now(UTC).date().isoformat() else 0

    def reset(self) -> None:
        with self._lock:
            self._day, self._count = "", 0


daily_cap = _DailyCap()

# Event fields safe and useful to show in the browser.
EVENT_KEYS = {
    "node",
    "message",
    "at",
    "missing",
    "injection_flags",
    "steps",
    "dropped",
    "chunks",
    "blocked",
    "tools_ok",
    "tools_failed",
    "recommendation",
    "passed",
    "problems",
    "reasons",
    "by",
}


def _service() -> AgentService | None:
    service = get_service()
    if service is None or not service.models_available():
        return None
    return service


def _demo_run(service: AgentService, run_id: str) -> RunRecord:
    rec = service.store.get(run_id)
    if rec is None or rec.api_key_label != DEMO_LABEL:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Demo run not found")
    return rec


@router.get("", response_class=HTMLResponse)
def demo_page(request: Request, settings: SettingsDep) -> Response:
    available = settings.demo_enabled and _service() is not None
    return templates.TemplateResponse(
        request,
        "demo.html",
        {
            "scenarios": SCENARIOS,
            "available": available,
            "remaining": max(0, settings.demo_daily_limit - daily_cap.used()),
        },
    )


class DemoIn(BaseModel):
    text: str = Field(min_length=10, max_length=1500)


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
@ratelimit.demo_limit
def start_demo(
    request: Request,
    response: Response,
    body: DemoIn,
    settings: SettingsDep,
    background: BackgroundTasks,
) -> dict[str, str]:
    service = _service()
    if not settings.demo_enabled or service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The live demo is offline")
    if not daily_cap.take(settings.demo_daily_limit):
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Today's demo allowance is used up. Please come back tomorrow.",
        )
    rec = service.start(
        text=body.text,
        requester=DEMO_REQUESTER,
        api_key_label=DEMO_LABEL,
        create_po=False,
        execute=False,
    )
    background.add_task(service.run_in_background, rec.run_id)
    return {"run_id": rec.run_id}


def _view(service: AgentService, rec: RunRecord) -> dict[str, Any]:
    state = service.graph.get_state({"configurable": {"thread_id": rec.run_id}}).values or {}
    pending = rec.pending or {}
    return {
        "run_id": rec.run_id,
        "status": rec.status,
        "events": [
            {k: v for k, v in e.items() if k in EVENT_KEYS} for e in state.get("events", [])
        ],
        "spec": state.get("spec"),
        "plan": [c["tool"] for c in (state.get("plan") or {}).get("tool_calls", [])],
        "sources": [
            {k: c.get(k) for k in ("id", "title", "section", "similarity", "content")}
            for c in state.get("retrieved", [])
        ],
        "blocked_sources": state.get("blocked_chunks", []),
        "tools": [
            {k: r.get(k) for k in ("tool", "ok", "args", "output", "error")}
            for r in state.get("tool_results", [])
        ],
        "facts": state.get("facts"),
        "draft": state.get("draft"),
        "checks": state.get("checks"),
        "route": state.get("route"),
        "review": state.get("review"),
        "pending": {
            k: pending.get(k)
            for k in ("kind", "reasons", "questions", "missing_fields", "allowed_actions")
        }
        if pending
        else None,
        "result": rec.result,
        "error": rec.error,
    }


@router.get("/runs/{run_id}")
@ratelimit.demo_poll_limit
def demo_status(request: Request, response: Response, run_id: str) -> dict[str, Any]:
    service = get_service()
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The live demo is offline")
    return _view(service, _demo_run(service, run_id))


class DemoAnswer(BaseModel):
    action: Literal["approve", "reject", "answer"]
    comment: Annotated[str, Field(max_length=500)] = ""
    fields: dict[str, Any] | None = None


@router.post("/runs/{run_id}/answer", status_code=status.HTTP_202_ACCEPTED)
@ratelimit.demo_limit
def demo_answer(
    request: Request,
    response: Response,
    run_id: str,
    body: DemoAnswer,
    background: BackgroundTasks,
) -> dict[str, str]:
    service = get_service()
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The live demo is offline")
    rec = _demo_run(service, run_id)
    if rec.status != "pending_approval":
        raise HTTPException(status.HTTP_409_CONFLICT, "This run is not waiting for an answer")
    kind = (rec.pending or {}).get("kind", "review")
    payload = body.model_dump(exclude_none=True)
    if body.action == "reject" and not body.comment.strip():
        payload["comment"] = "Rejected in the demo"
    try:
        ApprovalAction.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            exc.errors()[0]["msg"].removeprefix("Value error, "),
        ) from exc
    if body.action not in ALLOWED.get(kind, set()):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"'{body.action}' is not possible here"
        )

    def resume() -> None:
        with contextlib.suppress(RunNotPendingError):  # answered twice: the first one wins
            service.resume(run_id, payload, actor=DEMO_REVIEWER)

    background.add_task(resume)
    return {"run_id": run_id}
