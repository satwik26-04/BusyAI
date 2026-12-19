"""Graph state. Plain JSON-friendly values so checkpoints serialize cleanly to Postgres."""

import operator
from typing import Annotated, Any, Literal, TypedDict

RunStatus = Literal["running", "pending_approval", "completed", "rejected", "failed"]


class AgentState(TypedDict, total=False):
    # Input
    run_id: str
    text: str
    requester: str
    hints: dict[str, Any]
    create_po: bool
    today: str

    # Working data
    spec: dict[str, Any]
    missing_fields: list[str]
    ambiguities: list[str]
    plan: dict[str, Any]
    retrieved: list[dict[str, Any]]
    blocked_chunks: list[str]
    tool_results: list[dict[str, Any]]
    steps_used: int
    facts: dict[str, Any]
    draft: dict[str, Any] | None
    checks: dict[str, Any]
    revisions: int
    route: dict[str, Any]
    review: dict[str, Any] | None
    purchase_order: dict[str, Any] | None

    # Accounting (appended by every node that calls a model)
    llm_calls: Annotated[list[dict[str, Any]], operator.add]
    events: Annotated[list[dict[str, Any]], operator.add]

    # Output
    status: RunStatus
    result: dict[str, Any] | None
