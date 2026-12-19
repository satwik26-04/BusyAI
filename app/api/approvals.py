"""Approvals API: list paused runs and approve, edit, reject or answer them. Reviewer key required.

The approval id is the run id: a run waits on at most one question at a time.
"""

from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, model_validator

from app.api.deps import require_reviewer
from app.api.requests import RunOut, ServiceDep, to_out
from app.graph.service import AuditEntry, RunNotFoundError, RunNotPendingError

router = APIRouter(prefix="/approvals", tags=["approvals"])

ReviewerDep = Annotated[str, Depends(require_reviewer)]


class ApprovalSummary(BaseModel):
    id: str
    kind: str | None
    created_at: datetime
    updated_at: datetime
    requester: str
    request_text: str
    recommendation: str | None
    amount: float | None
    currency: str | None
    vendor: str | None
    reasons: list[str]


class ApprovalDetail(BaseModel):
    id: str
    run: RunOut
    requester: str
    request_text: str
    audit: list[dict[str, Any]]


class ApprovalAction(BaseModel):
    action: Literal["approve", "edit", "reject", "answer"]
    comment: str = Field("", max_length=2000)
    decision: dict[str, Any] | None = Field(None, description="The edited Decision, for 'edit'")
    fields: dict[str, Any] | None = Field(
        None, description="Values for missing fields, for 'answer' on a clarification"
    )

    @model_validator(mode="after")
    def _payload_matches_action(self) -> "ApprovalAction":
        if self.action == "edit" and not self.decision:
            raise ValueError("'edit' needs the edited decision")
        if self.action == "answer" and not self.fields:
            raise ValueError("'answer' needs fields")
        if self.action == "reject" and not self.comment.strip():
            raise ValueError("'reject' needs a reason in comment")
        return self


ALLOWED = {
    "review": {"approve", "edit", "reject"},
    "confirm_purchase_order": {"approve", "reject"},
    "clarification": {"answer", "reject"},
}


def summarize(rec: Any) -> ApprovalSummary:
    pending = rec.pending or {}
    spec = pending.get("spec") or {}
    draft = pending.get("draft") or {}
    return ApprovalSummary(
        id=rec.run_id,
        kind=pending.get("kind"),
        created_at=rec.created_at,
        updated_at=rec.updated_at,
        requester=rec.requester,
        request_text=rec.request_text,
        recommendation=draft.get("recommendation"),
        amount=spec.get("amount"),
        currency=spec.get("currency"),
        vendor=spec.get("vendor"),
        reasons=pending.get("reasons") or pending.get("questions") or [],
    )


def audit_dicts(entries: list[AuditEntry]) -> list[dict[str, Any]]:
    return [
        {
            "at": e.created_at.isoformat(),
            "actor": e.actor,
            "action": e.action,
            "kind": e.kind,
            "comment": e.comment,
            "changes": e.changes,
        }
        for e in entries
    ]


@router.get("", response_model=list[ApprovalSummary])
def list_approvals(
    reviewer: ReviewerDep,
    service: ServiceDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ApprovalSummary]:
    # Public demo runs are answered by demo visitors, not by real reviewers.
    runs = service.store.list_runs("pending_approval", limit, exclude_label="demo")
    return [summarize(r) for r in runs]


@router.get("/{run_id}", response_model=ApprovalDetail)
def get_approval(run_id: str, reviewer: ReviewerDep, service: ServiceDep) -> ApprovalDetail:
    rec = service.store.get(run_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    return ApprovalDetail(
        id=run_id,
        run=to_out(rec),
        requester=rec.requester,
        request_text=rec.request_text,
        audit=audit_dicts(service.store.audit_trail(run_id)),
    )


@router.post("/{run_id}", response_model=RunOut)
def act_on_approval(
    run_id: str, body: ApprovalAction, reviewer: ReviewerDep, service: ServiceDep
) -> RunOut:
    rec = service.store.get(run_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    if rec.status != "pending_approval":
        raise HTTPException(status.HTTP_409_CONFLICT, f"Run is {rec.status}, not pending approval")
    kind = (rec.pending or {}).get("kind", "review")
    if body.action not in ALLOWED.get(kind, set()):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"'{body.action}' is not allowed on a {kind}; use one of {sorted(ALLOWED[kind])}",
        )
    if kind == "review" and rec.requester == reviewer:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Reviewers cannot approve their own request")
    answer = body.model_dump(exclude_none=True)
    try:
        after = service.resume(run_id, answer, actor=reviewer)
    except RunNotPendingError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "Run was already handled") from exc
    except RunNotFoundError as exc:  # pragma: no cover - checked above
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found") from exc
    return to_out(after)
