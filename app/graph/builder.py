"""Wire the nodes into a LangGraph state machine.

parse -> [clarify]* -> plan -> act -> (abstain | draft -> verify -> [revise -> draft -> verify])
      -> route -> (human_review | confirm_po)? -> create_po? -> finalize
"""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.nodes import Deps, Nodes
from app.graph.state import AgentState


def _after_parse(state: AgentState) -> str:
    return "clarify" if state.get("missing_fields") else "plan"


def _after_clarify(state: AgentState) -> str:
    if state.get("status") == "rejected":
        return "finalize"
    return "clarify" if state.get("missing_fields") else "plan"


def _after_act(state: AgentState) -> str:
    return "abstain" if state.get("checks", {}).get("abstain", {}).get("triggered") else "draft"


def _after_verify(state: AgentState) -> str:
    checks = state.get("checks", {})
    fixable = bool(checks.get("problems")) and not state.get("facts", {}).get("draft_unavailable")
    if not checks.get("passed") and fixable and state.get("revisions", 0) < 1:
        return "revise"
    return "route"


def _wants_po(state: AgentState) -> bool:
    draft = state.get("draft") or {}
    return bool(state.get("create_po")) and draft.get("recommendation") == "approve"


def _after_route(state: AgentState) -> str:
    if state.get("route", {}).get("mode") == "human":
        return "human_review"
    return "confirm_po" if _wants_po(state) else "finalize"


def _after_review(state: AgentState) -> str:
    review = state.get("review")
    if review is None:
        return "human_review"  # an invalid edit: ask again
    if review.get("action") == "reject":
        return "finalize"
    return "create_po" if _wants_po(state) else "finalize"


def _after_confirm(state: AgentState) -> str:
    return "create_po" if (state.get("review") or {}).get("action") == "approve" else "finalize"


def build_graph(
    deps: Deps, checkpointer: BaseCheckpointSaver[Any] | None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    n = Nodes(deps)
    g = StateGraph(AgentState)
    for name in (
        "parse",
        "clarify",
        "plan",
        "act",
        "abstain",
        "draft",
        "verify",
        "revise",
        "route",
        "human_review",
        "confirm_po",
        "create_po",
        "finalize",
    ):
        g.add_node(name, getattr(n, name))

    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", _after_parse, ["clarify", "plan"])
    g.add_conditional_edges("clarify", _after_clarify, ["clarify", "plan", "finalize"])
    g.add_edge("plan", "act")
    g.add_conditional_edges("act", _after_act, ["abstain", "draft"])
    g.add_edge("abstain", "route")
    g.add_edge("draft", "verify")
    g.add_conditional_edges("verify", _after_verify, ["revise", "route"])
    g.add_edge("revise", "draft")
    g.add_conditional_edges("route", _after_route, ["human_review", "confirm_po", "finalize"])
    g.add_conditional_edges(
        "human_review", _after_review, ["human_review", "create_po", "finalize"]
    )
    g.add_conditional_edges("confirm_po", _after_confirm, ["create_po", "finalize"])
    g.add_edge("create_po", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
