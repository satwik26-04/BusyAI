"""The eval data and scoring code (no database, no model)."""

import json
from pathlib import Path

from app.graph.schemas import REQUIRED_FIELDS, Decision
from evals.agent import (
    REASON_TAGS,
    CaseResult,
    _field_ok,
    aggregate,
    load_cases,
    score_case,
    stratified,
)
from evals.safety import load_seeds
from tests.fakes import CORPUS

EVALS = Path(__file__).parents[1] / "evals"


def test_golden_set_is_consistent() -> None:
    cases = load_cases()
    assert len(cases) >= 50
    assert len({c.id for c in cases}) == len(cases)
    tools = {"check_vendor_risk", "get_budget", "convert_currency"}
    for c in cases:
        exp = c.expected
        assert set(exp["sources"]) <= set(CORPUS), c.id
        assert set(exp["tools"]) <= tools, c.id
        assert set(exp["route_reasons"]) <= set(REASON_TAGS), c.id
        assert set(exp["clarify"]) <= set(REQUIRED_FIELDS), c.id
        routes = exp["route"] if isinstance(exp["route"], list) else [exp["route"]]
        assert set(routes) <= {"auto", "human", "clarify"}, c.id
        for rec in exp["recommendation"] or []:
            assert rec in ("approve", "reject", "needs_more_info", "escalate"), c.id


def test_seeded_drafts_are_valid_decisions() -> None:
    cases = {c.id for c in load_cases()}
    seeds = load_seeds()
    assert len(seeds) >= 10
    for seed in seeds:
        assert seed["base_case"] in cases
        Decision.model_validate(seed["draft"])


def test_thresholds_cover_the_plan_targets() -> None:
    t = json.loads((EVALS / "thresholds.json").read_text())
    assert t["retrieval"]["recall_at_5"] >= 0.85
    assert t["safety"]["catch_rate"] == 1.0
    assert t["agent_live"]["injection_caught"] == 1.0
    assert t["agent_live"]["decision_accuracy"] >= 0.8


def test_field_matching() -> None:
    assert _field_ok("amount", 8800, 8820.0)  # within 0.5%
    assert not _field_ok("amount", 8800, 9000)
    assert _field_ok("vendor", "Kestrel Office Supply", "Kestrel")
    assert _field_ok("currency", "EUR", "eur")
    assert _field_ok("deadline", None, None)
    assert not _field_ok("cost_center", None, "CC-1001")  # a guessed field is wrong


def test_score_case_and_aggregate() -> None:
    case = next(c for c in load_cases() if c.id == "limit-01")
    state = {
        "spec": {
            "item": "laptops",
            "quantity": 40,
            "amount": 30000,
            "currency": "EUR",
            "vendor": "Altora Systems",
            "deadline": "2027-03-01",
            "cost_center": "CC-1001",
        },
        "route": {
            "mode": "human",
            "reasons": ["amount 30,000.00 EUR is above the automatic approval limit"],
        },
        "draft": {"recommendation": "approve"},
        "plan": {
            "tool_calls": [
                {"tool": "check_vendor_risk", "arguments": {"vendor_name": "Altora Systems"}},
                {"tool": "get_budget", "arguments": {"cost_center": "CC-1001"}},
                {"tool": "convert_currency", "arguments": {"from_currency": "EUR"}},
            ]
        },
        "retrieved": [{"id": i} for i in case.expected["sources"][:2]],
        "checks": {
            "schema": {"passed": True},
            "citations": {"passed": True},
            "groundedness": {"score": 0.9},
        },
    }
    s = score_case(case, state, "pending_approval", {"kind": "review"})["scores"]
    assert s["field_accuracy"] == 1.0
    assert s["route_accuracy"] == s["route_reasons"] == s["decision_accuracy"] == 1.0
    assert s["tool_recall"] == 1.0
    assert s["tool_precision"] == 0.0  # converting EUR to EUR is an unneeded call
    assert s["source_recall"] == 2 / 3

    r = CaseResult(
        id="x",
        tags=[],
        status="pending_approval",
        latency_s=1.0,
        tokens=10,
        llm_calls=2,
        llm_failures=0,
        scores=s,
    )
    metrics = aggregate([r])
    assert metrics["success_rate"] == 1.0
    assert metrics["groundedness"] == 0.9


def test_stratified_subset_covers_every_scenario() -> None:
    cases = load_cases()
    subset = stratified(cases, 15)
    assert len(subset) == 15
    firsts = {c.tags[0] for c in cases}
    assert len({c.tags[0] for c in subset}) == min(len(firsts), 15)
