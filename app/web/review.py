"""Reviewer pages (Jinja + HTMX): queue, detail with sources/tools/draft/checks, and actions.

Reviewers sign in with their reviewer key once; it is kept in an HttpOnly, SameSite=Strict cookie.
Every POST also checks the Origin header, so another site cannot submit a decision.

While `open_review_until` lies in the future, the pages are open to everyone: visitors act as
"Guest reviewer" and also see public demo runs. Afterwards the key is required again.
"""

import json
import math
from datetime import UTC, datetime
from typing import Annotated, Any
from urllib.parse import urlparse

from fastapi import APIRouter, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError

from app.api.approvals import ALLOWED, ApprovalAction, audit_dicts, summarize
from app.api.deps import REVIEWER_COOKIE, SettingsDep, reviewer_for
from app.graph.runtime import get_service
from app.graph.service import AgentService, RunNotPendingError
from app.ratelimit import login_limit
from app.settings import Settings
from app.web.routes import templates

router = APIRouter(prefix="/review", include_in_schema=False)

GUEST_REVIEWER = "Guest reviewer"


def _service() -> AgentService:
    service = get_service()
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The agent is not available")
    return service


def _reviewer(request: Request, settings: SettingsDep) -> str | None:
    named = reviewer_for(settings, request.cookies.get(REVIEWER_COOKIE))
    if named is None and settings.review_is_open():
        return GUEST_REVIEWER
    return named


def _window(settings: Settings, reviewer: str | None) -> dict[str, Any]:
    """Template values for the open-preview banner and the guest navigation."""
    if not settings.review_is_open() or settings.open_review_until is None:
        return {"open_until": None, "days_left": 0, "guest": False}
    until = settings.open_review_until
    if until.tzinfo is None:
        until = until.replace(tzinfo=UTC)
    seconds = (until - datetime.now(UTC)).total_seconds()
    return {
        "open_until": until,
        "days_left": max(1, math.ceil(seconds / 86400)),
        "guest": reviewer == GUEST_REVIEWER,
    }


def _check_origin(request: Request) -> None:
    origin = request.headers.get("origin") or request.headers.get("referer")
    if origin and urlparse(origin).netloc != request.url.netloc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Cross-site request refused")


@router.get("", response_class=HTMLResponse)
def queue(request: Request, settings: SettingsDep) -> Response:
    reviewer = _reviewer(request, settings)
    if reviewer is None:
        return templates.TemplateResponse(
            request,
            "review_login.html",
            {"configured": bool(settings.reviewers), "error": None, **_window(settings, None)},
        )
    service = _service()
    # Demo runs belong to demo visitors; real reviewers see them only during the open preview.
    hide = None if settings.review_is_open() else "demo"
    waiting = service.store.list_runs("pending_approval", 100, exclude_label=hide)
    pending = [summarize(r) for r in waiting]
    recent = [
        r
        for r in service.store.list_runs(None, 25, exclude_label=hide)
        if r.status != "pending_approval"
    ][:10]
    return templates.TemplateResponse(
        request,
        "review_list.html",
        {"reviewer": reviewer, "pending": pending, "recent": recent, **_window(settings, reviewer)},
    )


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, settings: SettingsDep) -> Response:
    """Sign in with a named key, also during the open preview."""
    return templates.TemplateResponse(
        request,
        "review_login.html",
        {"configured": bool(settings.reviewers), "error": None, **_window(settings, None)},
    )


@router.post("/login", response_class=HTMLResponse)
@login_limit
def login(
    request: Request, settings: SettingsDep, key: Annotated[str, Form(max_length=200)]
) -> Response:
    _check_origin(request)
    if reviewer_for(settings, key) is None:
        return templates.TemplateResponse(
            request,
            "review_login.html",
            {
                "configured": bool(settings.reviewers),
                "error": "That reviewer key is not valid.",
                **_window(settings, None),
            },
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    response = RedirectResponse("/review", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        REVIEWER_COOKIE,
        key,
        httponly=True,
        samesite="strict",
        secure=settings.environment == "prod",
        max_age=8 * 3600,
    )
    return response


@router.post("/logout")
def logout(request: Request) -> Response:
    _check_origin(request)
    response = RedirectResponse("/review", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie(REVIEWER_COOKIE)
    return response


@router.get("/{run_id}", response_class=HTMLResponse)
def detail(run_id: str, request: Request, settings: SettingsDep) -> Response:
    reviewer = _reviewer(request, settings)
    if reviewer is None:
        return RedirectResponse("/review", status_code=status.HTTP_303_SEE_OTHER)
    service = _service()
    rec = service.store.get(run_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    return templates.TemplateResponse(
        request,
        "review_detail.html",
        {**_context(service, rec, reviewer), **_window(settings, reviewer)},
    )


def _context(service: AgentService, rec: Any, reviewer: str) -> dict[str, Any]:
    pending = rec.pending or {}
    result = rec.result or {}
    draft = pending.get("draft") or result.get("decision") or {}
    return {
        "reviewer": reviewer,
        "run": rec,
        "pending": pending,
        "kind": pending.get("kind"),
        "spec": pending.get("spec") or result.get("request") or {},
        "draft": draft,
        "draft_json": json.dumps(draft, indent=2, ensure_ascii=False),
        "checks": pending.get("checks") or result.get("checks") or {},
        "facts": pending.get("facts") or result.get("facts") or {},
        "sources": pending.get("sources") or result.get("sources") or [],
        "tools": pending.get("tool_results") or result.get("tool_results") or [],
        "reasons": pending.get("reasons") or (result.get("route") or {}).get("reasons") or [],
        "allowed": sorted(ALLOWED.get(pending.get("kind", ""), set())),
        "own_request": rec.requester == reviewer,
        "audit": audit_dicts(service.store.audit_trail(rec.run_id)),
        "result": result,
    }


@router.post("/{run_id}/decide", response_class=HTMLResponse)
async def decide(run_id: str, request: Request, settings: SettingsDep) -> Response:
    _check_origin(request)
    reviewer = _reviewer(request, settings)
    if reviewer is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in again")
    form = await request.form()
    action = str(form.get("action", ""))
    comment = str(form.get("comment", "")).strip()
    payload: dict[str, Any] = {"action": action, "comment": comment}
    error = None
    if action == "edit":
        try:
            payload["decision"] = json.loads(str(form.get("decision_json", "")))
        except json.JSONDecodeError as exc:
            error = f"The edited decision is not valid JSON: {exc.msg} (line {exc.lineno})."
    if action == "answer":
        payload["fields"] = {
            k.removeprefix("field_"): v
            for k, v in form.items()
            if k.startswith("field_") and str(v).strip()
        }
    service = _service()
    rec = service.store.get(run_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    kind = (rec.pending or {}).get("kind", "review")
    if error is None:
        try:
            ApprovalAction.model_validate(payload)
        except ValidationError as exc:
            error = "; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())
    if error is None and action not in ALLOWED.get(kind, set()):
        error = f"'{action}' is not available here."
    if error is None and kind == "review" and rec.requester == reviewer:
        error = "You cannot review your own request."
    if error is None:
        try:
            rec = service.resume(run_id, payload, actor=reviewer)
        except RunNotPendingError:
            error = "Someone else already handled this run."
            rec = service.store.get(run_id) or rec
    return templates.TemplateResponse(
        request,
        "_review_outcome.html",
        {"run": rec, "error": error, "action": action},
        status_code=status.HTTP_200_OK if error is None else status.HTTP_422_UNPROCESSABLE_CONTENT,
    )
