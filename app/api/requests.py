"""Public request API: submit a free-text purchase request, then poll its status."""

from datetime import datetime
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from pydantic import BaseModel, Field

from app.api.deps import require_api_key
from app.graph.runtime import get_service
from app.graph.service import AgentService, RunRecord
from app.graph.state import RunStatus
from app.ratelimit import requests_limit

router = APIRouter(tags=["requests"])

CallerDep = Annotated[str, Depends(require_api_key)]


class RequestIn(BaseModel):
    text: str = Field(
        min_length=5,
        max_length=4000,
        examples=["We need 8 standard laptops from Altora Systems for 8,800 EUR by 2027-02-15."],
    )
    requester: str | None = Field(None, max_length=200, description="Who is asking")
    cost_center: str | None = Field(None, max_length=20, description="e.g. CC-1001")
    create_po: bool = Field(
        False, description="Create a purchase order after approval (always confirmed by a person)"
    )


class RunOut(BaseModel):
    run_id: str
    status: RunStatus
    created_at: datetime
    updated_at: datetime
    result: dict[str, Any] | None = None
    pending: dict[str, Any] | None = Field(
        None, description="What the run is waiting for when status is pending_approval"
    )
    error: dict[str, Any] | None = None


def to_out(rec: RunRecord) -> RunOut:
    return RunOut(
        run_id=rec.run_id,
        status=rec.status,
        created_at=rec.created_at,
        updated_at=rec.updated_at,
        result=rec.result,
        pending=rec.pending,
        error=rec.error,
    )


def require_service() -> AgentService:
    service = get_service()
    if service is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The agent is not available: database not configured",
        )
    return service


ServiceDep = Annotated[AgentService, Depends(require_service)]


@router.post("/requests", response_model=RunOut)
@requests_limit
def submit_request(
    request: Request,
    body: RequestIn,
    caller: CallerDep,
    service: ServiceDep,
    response: Response,
    background: BackgroundTasks,
    wait: Annotated[
        bool, Query(description="false: return at once and poll GET /requests/{id}")
    ] = True,
) -> RunOut:
    if not service.models_available():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No language model is configured")
    rec = service.start(
        text=body.text,
        requester=body.requester or caller,
        api_key_label=caller,
        hints={"cost_center": body.cost_center},
        create_po=body.create_po,
        execute=wait,
    )
    if not wait:
        background.add_task(service.run_in_background, rec.run_id)
    if rec.status in ("running", "pending_approval"):
        response.status_code = status.HTTP_202_ACCEPTED
    return to_out(rec)


@router.get("/requests/{run_id}", response_model=RunOut)
def get_request(run_id: str, caller: CallerDep, service: ServiceDep) -> RunOut:
    rec = service.store.get(run_id)
    # Callers only see their own runs; a foreign run looks the same as a missing one.
    if rec is None or rec.api_key_label != caller:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    return to_out(rec)
