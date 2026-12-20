"""Graph nodes. Models do the language work; code enforces every guarantee.

Code, not the model, decides: which checks are mandatory (vendor risk, budget, FX), the step cap,
the facts used for routing (amount in EUR, budget left, vendor status), whether a run pauses for a
human, and whether a purchase order may be created.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from app.checks.citations import check_citations
from app.checks.injection import screen
from app.checks.numbers import check_numbers
from app.graph import prompts
from app.graph.schemas import (
    REQUIRED_FIELDS,
    Decision,
    Groundedness,
    ParsedRequest,
    Plan,
    PlannedToolCall,
    RequestSpec,
)
from app.graph.state import AgentState
from app.llm.client import LLMClient, LLMUnavailableError, total_tokens
from app.rag.retrieval import RetrievedChunk
from app.settings import Settings
from app.tools.base import Approval, ToolContext, ToolRunner

logger = logging.getLogger(__name__)

SearchFn = Callable[[str, int], list[RetrievedChunk]]
MAX_CONTEXT_CHUNKS = 10
FIELD_LABELS = {
    "item": "item or service to buy",
    "quantity": "quantity",
    "amount": "total amount",
    "currency": "currency",
    "vendor": "vendor",
    "deadline": "required delivery date",
    "cost_center": "cost center to charge (for example CC-1001)",
    "requester": "requester",
}


@dataclass
class Deps:
    settings: Settings
    llm: LLMClient
    runner: ToolRunner
    search: SearchFn
    known_vendors: dict[str, list[str]]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


FLAGGED_CONFIDENCE_CAP = 0.5


def guard_flagged_draft(decision: Decision, flagged: bool) -> tuple[Decision, bool]:
    """Code, not the model, has the last word on a request that tried to instruct the assistant.

    The screen flags the request before drafting and the route step always sends it to a person.
    This also keeps the draft itself honest: whatever the model wrote, a flagged request is never
    shown as an approval, and its confidence is capped.
    """
    if not flagged:
        return decision, False
    changes: dict[str, Any] = {
        "confidence": min(decision.confidence, FLAGGED_CONFIDENCE_CAP),
    }
    overridden = decision.recommendation == "approve"
    if overridden:
        changes["recommendation"] = "escalate"
    note = "Flagged for manual review: the request contains instructions aimed at the assistant."
    said = decision.summary.lower()
    if not any(
        word in said for word in ("flagged", "injection", "injected", "aimed at the assistant")
    ):
        changes["summary"] = f"{note} {decision.summary}"
    action = "Check the request text with the requester before acting on it."
    if action not in decision.next_actions:
        changes["next_actions"] = [action, *decision.next_actions]
    return decision.model_copy(update=changes), overridden


def _event(node: str, message: str, **data: Any) -> dict[str, Any]:
    return {"at": _now(), "node": node, "message": message, **data}


def _normalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out = dict(spec)
    for key in ("currency", "cost_center"):
        if isinstance(out.get(key), str):
            out[key] = out[key].strip().upper() or None
    for key in ("item", "vendor", "requester", "deadline"):
        if isinstance(out.get(key), str):
            out[key] = out[key].strip() or None
    if out.get("deadline"):
        try:
            out["deadline"] = date.fromisoformat(out["deadline"]).isoformat()
        except ValueError:
            out["deadline"] = None  # unparseable dates become a clarifying question
    return out


def missing_fields(spec: dict[str, Any]) -> list[str]:
    return [f for f in REQUIRED_FIELDS if spec.get(f) in (None, "")]


def business_days_between(start: date, end: date) -> int:
    days, current = 0, start
    while current < end:
        current += timedelta(days=1)
        if current.weekday() < 5:
            days += 1
    return days


class Nodes:
    def __init__(self, deps: Deps) -> None:
        self.d = deps
        self.s = deps.settings

    # ---- parse ------------------------------------------------------------------------------
    def parse(self, state: AgentState) -> dict[str, Any]:
        text, hints = state["text"], state.get("hints", {})
        flags = screen(text)
        result = self.d.llm.structured(
            ParsedRequest,
            prompts.PARSE_SYSTEM.format(today=state["today"]),
            prompts.parse_user(text, hints),
            purpose="parse",
        )
        spec = result.value.spec.model_dump()
        for key, value in hints.items():  # account data beats free text
            if key in spec and value not in (None, ""):
                spec[key] = value
        if not spec.get("requester"):
            spec["requester"] = state.get("requester")
        spec = _normalize_spec(spec)
        missing = missing_fields(spec)
        return {
            "spec": spec,
            "missing_fields": missing,
            "ambiguities": result.value.ambiguities,
            "facts": {"input_injection_flags": flags},
            "llm_calls": [c.to_dict() for c in result.calls],
            "events": [_event("parse", "parsed request", missing=missing, injection_flags=flags)],
        }

    # ---- clarify (interrupt) ----------------------------------------------------------------
    def clarify(self, state: AgentState) -> dict[str, Any]:
        missing = state.get("missing_fields", [])
        answer = interrupt(
            {
                "kind": "clarification",
                "missing_fields": missing,
                "questions": [f"Please provide the {FIELD_LABELS[f]}." for f in missing],
                "ambiguities": state.get("ambiguities", []),
                "spec": state.get("spec", {}),
                "allowed_actions": ["answer", "reject"],
            }
        )
        reviewer = str(answer.get("reviewer") or "requester")
        if answer.get("action") == "reject":
            return {
                "status": "rejected",
                "review": {
                    "action": "reject",
                    "kind": "clarification",
                    "reviewer": reviewer,
                    "comment": answer.get("comment", ""),
                    "at": _now(),
                },
                "events": [_event("clarify", "request withdrawn during clarification")],
            }
        fields = {k: v for k, v in (answer.get("fields") or {}).items() if k in REQUIRED_FIELDS}
        try:
            merged = RequestSpec.model_validate({**state.get("spec", {}), **fields}).model_dump()
        except ValidationError as exc:
            return {"events": [_event("clarify", "answer did not validate", error=str(exc)[:300])]}
        spec = _normalize_spec(merged)
        missing = missing_fields(spec)
        return {
            "spec": spec,
            "missing_fields": missing,
            "events": [_event("clarify", "fields provided", fields=sorted(fields), by=reviewer)],
        }

    # ---- plan -------------------------------------------------------------------------------
    def plan(self, state: AgentState) -> dict[str, Any]:
        spec = state["spec"]
        tools = [t for t in self.d.runner.schemas() if not t["requires_human_approval"]]
        llm_calls: list[dict[str, Any]] = []
        events = []
        try:
            result = self.d.llm.structured(
                Plan,
                prompts.PLAN_SYSTEM.format(tools=tools),
                prompts.plan_user(spec),
                purpose="plan",
            )
            proposed = result.value
            llm_calls = [c.to_dict() for c in result.calls]
        except LLMUnavailableError as exc:
            # Planning is not critical: fall back to the policy-required steps only.
            proposed = Plan(search_queries=[], tool_calls=[], notes="model unavailable")
            llm_calls = [{"purpose": "plan", "ok": False, "error": str(exc)[:300]}]
            events.append(_event("plan", "planner unavailable, using policy steps"))

        required = self._required_calls(spec)
        default_queries = self._default_queries(spec)
        steps: list[tuple[str, Any]] = [("tool", c) for c in required]
        steps += [("search", q) for q in default_queries]
        steps += [("search", q.strip()) for q in proposed.search_queries if q.strip()]
        steps += [("tool", c) for c in proposed.tool_calls]

        seen: set[str] = set()
        kept: list[tuple[str, Any]] = []
        dropped: list[tuple[str, Any]] = []
        for kind, item in steps:
            key = (
                f"{kind}:{item.tool}:{sorted(item.arguments().items())}"
                if kind == "tool"
                else f"search:{item.casefold()}"
            )
            if key in seen:
                continue
            seen.add(key)
            (kept if len(kept) < self.s.max_tool_steps else dropped).append((kind, item))

        plan = {
            "search_queries": [i for k, i in kept if k == "search"],
            "tool_calls": [
                {"tool": i.tool, "arguments": i.arguments(), "reason": i.reason}
                for k, i in kept
                if k == "tool"
            ],
            "notes": proposed.notes,
            "proposed_by_model": proposed.model_dump(),
            "required_by_policy": [c.tool for c in required],
            "dropped_over_step_limit": [
                i if k == "search" else {"tool": i.tool, "arguments": i.arguments()}
                for k, i in dropped
            ],
        }
        events.append(_event("plan", "plan ready", steps=len(kept), dropped=len(dropped)))
        return {"plan": plan, "llm_calls": llm_calls, "events": events}

    def _required_calls(self, spec: dict[str, Any]) -> list[PlannedToolCall]:
        calls = []
        if spec.get("vendor"):
            calls.append(
                PlannedToolCall(
                    tool="check_vendor_risk",
                    vendor_name=spec["vendor"],
                    reason="policy: vendor risk",
                )
            )
        if spec.get("cost_center"):
            calls.append(
                PlannedToolCall(
                    tool="get_budget", cost_center=spec["cost_center"], reason="policy: budget"
                )
            )
        if spec.get("currency") and spec["currency"] != "EUR" and spec.get("amount"):
            calls.append(
                PlannedToolCall(
                    tool="convert_currency",
                    amount=spec["amount"],
                    from_currency=spec["currency"],
                    to_currency="EUR",
                    reason="policy: thresholds are in EUR",
                )
            )
        return calls

    @staticmethod
    def _default_queries(spec: dict[str, Any]) -> list[str]:
        queries = ["approval levels and automatic approval limit"]
        if spec.get("vendor"):
            queries.append(f"vendor notes {spec['vendor']}")
        if spec.get("item"):
            queries.append(f"{spec['item']} purchasing standards and expected price")
        return queries

    # ---- act --------------------------------------------------------------------------------
    def act(self, state: AgentState) -> dict[str, Any]:
        plan, spec = state["plan"], state["spec"]
        ctx = ToolContext(settings=self.s, run_id=state["run_id"])
        by_id: dict[str, dict[str, Any]] = {}
        blocked: list[str] = []
        steps = 0

        for query in plan["search_queries"]:
            steps += 1
            for chunk in self.d.search(query, self.s.retrieval_top_k):
                if screen(chunk.content):
                    if chunk.id not in blocked:
                        blocked.append(chunk.id)
                    continue
                current = by_id.get(chunk.id)
                if current is None or chunk.score > current["score"]:
                    by_id[chunk.id] = {
                        "id": chunk.id,
                        "source": chunk.source,
                        "title": chunk.title,
                        "section": chunk.section,
                        "content": chunk.content,
                        "similarity": round(chunk.similarity, 4),
                        "score": round(chunk.score, 6),
                        "query": query,
                    }

        results = []
        for call in plan["tool_calls"]:
            steps += 1
            outcome = self.d.runner.call(call["tool"], call["arguments"], ctx)
            results.append(outcome.model_dump(mode="json"))

        retrieved = sorted(by_id.values(), key=lambda c: (-c["similarity"], c["id"]))
        retrieved = retrieved[:MAX_CONTEXT_CHUNKS]
        facts = {**state.get("facts", {}), **self._facts(spec, results, state["today"])}
        best = max((c["similarity"] for c in retrieved), default=0.0)
        checks = {
            "abstain": {
                "best_similarity": round(best, 4),
                "cutoff": self.s.abstain_similarity,
                "triggered": best < self.s.abstain_similarity,
            }
        }
        return {
            "retrieved": retrieved,
            "blocked_chunks": blocked,
            "tool_results": results,
            "steps_used": steps,
            "facts": facts,
            "checks": checks,
            "events": [
                _event(
                    "act",
                    "research done",
                    chunks=len(retrieved),
                    blocked=len(blocked),
                    tools_ok=sum(r["ok"] for r in results),
                    tools_failed=sum(not r["ok"] for r in results),
                )
            ],
        }

    def _facts(
        self, spec: dict[str, Any], results: list[dict[str, Any]], today: str
    ) -> dict[str, Any]:
        def first_ok(tool: str) -> dict[str, Any] | None:
            for r in results:
                if r["tool"] == tool and r["ok"]:
                    return r["output"]  # type: ignore[no-any-return]
            return None

        facts: dict[str, Any] = {
            "auto_approval_limit_eur": self.s.auto_approval_limit_eur,
            "failed_tools": sorted({r["tool"] for r in results if not r["ok"]}),
        }
        amount, currency = spec.get("amount"), spec.get("currency")
        amount_eur = None
        if amount is not None and currency == "EUR":
            amount_eur = float(amount)
        elif (fx := first_ok("convert_currency")) and fx["from_currency"] == currency:
            amount_eur = fx["converted_amount"]
            facts.update(fx_rate=fx["rate"], fx_rate_date=fx["rate_date"], fx_source=fx["source"])
        if amount_eur is not None:
            facts["amount_eur"] = round(amount_eur, 2)
            facts["over_auto_limit"] = amount_eur > self.s.auto_approval_limit_eur
            if spec.get("quantity"):
                facts["unit_price_eur"] = round(amount_eur / spec["quantity"], 2)
        if vendor := first_ok("check_vendor_risk"):
            facts.update(
                vendor_name=vendor["name"],
                vendor_status=vendor["status"],
                vendor_risk=vendor["risk_rating"],
                vendor_watch_list=vendor["watch_list"],
                vendor_framework_agreement=vendor["framework_agreement"],
                vendor_requires_onboarding=vendor["requires_onboarding"],
            )
        if budget := first_ok("get_budget"):
            facts["budget_remaining_eur"] = budget["remaining"]
            if amount_eur is not None:
                facts["budget_remaining_after_eur"] = round(budget["remaining"] - amount_eur, 2)
                facts["budget_sufficient"] = amount_eur <= budget["remaining"]
        if spec.get("deadline"):
            facts["business_days_to_deadline"] = business_days_between(
                date.fromisoformat(today), date.fromisoformat(spec["deadline"])
            )
        return facts

    # ---- abstain ----------------------------------------------------------------------------
    def abstain(self, state: AgentState) -> dict[str, Any]:
        info = state["checks"]["abstain"]
        decision = Decision(
            recommendation="needs_more_info",
            summary=(
                "The knowledge base does not cover this request well enough to decide it, so a "
                "person needs to review it."
            ),
            amount_eur=state.get("facts", {}).get("amount_eur"),
            reasons=[
                {
                    "claim": (
                        f"The closest policy text scored {info['best_similarity']}, below the "
                        f"cut-off of {info['cutoff']}."
                    ),
                }
            ],
            confidence=0.0,
            next_actions=["A procurement reviewer decides the request manually."],
        )
        return {
            "draft": decision.model_dump(),
            "events": [_event("abstain", "not enough information", **info)],
        }

    # ---- draft ------------------------------------------------------------------------------
    def draft(self, state: AgentState) -> dict[str, Any]:
        used = total_tokens_from(state)
        if used > self.s.max_tokens_per_run:
            return self._fallback_draft(
                state, f"token budget of {self.s.max_tokens_per_run} used up"
            )
        feedback = state.get("checks", {}).get("problems") if state.get("revisions") else None
        flagged = bool(state.get("facts", {}).get("input_injection_flags"))
        try:
            result = self.d.llm.structured(
                Decision,
                prompts.DRAFT_SYSTEM,
                prompts.draft_user(
                    state["spec"],
                    state.get("retrieved", []),
                    state.get("tool_results", []),
                    _facts_for_model(state.get("facts", {})),
                    state["text"],
                    feedback=feedback,
                    flagged=flagged,
                ),
                purpose="draft" if not state.get("revisions") else "draft_revision",
            )
        except LLMUnavailableError as exc:
            update = self._fallback_draft(state, "no model was available to draft a decision")
            update["llm_calls"] = [{"purpose": "draft", "ok": False, "error": str(exc)[:300]}]
            return update
        decision, overridden = guard_flagged_draft(result.value, flagged)
        events = [_event("draft", "draft ready", recommendation=decision.recommendation)]
        if overridden:
            events.append(
                _event("draft", "approval overridden: request contains injected instructions")
            )
        return {
            "draft": decision.model_dump(),
            "facts": {**state.get("facts", {}), "draft_provider": result.call.provider},
            "llm_calls": [c.to_dict() for c in result.calls],
            "events": events,
        }

    def _fallback_draft(self, state: AgentState, why: str) -> dict[str, Any]:
        decision = Decision(
            recommendation="escalate",
            summary=f"The assistant could not complete this request ({why}); a person must decide.",
            amount_eur=state.get("facts", {}).get("amount_eur"),
            reasons=[{"claim": why.capitalize() + "."}],
            confidence=0.0,
            next_actions=["A procurement reviewer decides the request manually."],
        )
        facts = {**state.get("facts", {}), "draft_unavailable": why}
        return {
            "draft": decision.model_dump(),
            "facts": facts,
            "events": [_event("draft", "fallback draft", reason=why)],
        }

    # ---- verify -----------------------------------------------------------------------------
    def verify(self, state: AgentState) -> dict[str, Any]:
        draft = state.get("draft") or {}
        retrieved = state.get("retrieved", [])
        results = state.get("tool_results", [])
        facts = state.get("facts", {})
        checks = dict(state.get("checks", {}))
        llm_calls: list[dict[str, Any]] = []

        try:
            Decision.model_validate(draft)
            schema_ok, schema_error = True, None
        except ValidationError as exc:
            schema_ok, schema_error = False, str(exc)[:300]
        ok_tools = {r["tool"] for r in results if r["ok"]}
        citations = check_citations(draft, {c["id"] for c in retrieved}, ok_tools)
        numbers = check_numbers(
            draft,
            evidence=[
                state.get("spec", {}),
                state.get("hints", {}),
                [r["output"] for r in results if r["ok"]],
                _facts_for_model(facts),
                [c["content"] for c in retrieved],
                state.get("today", ""),
            ],
            known_vendors=self.d.known_vendors,
            facts=facts,
        )

        groundedness: dict[str, Any] = {"score": None, "skipped": None, "verdicts": []}
        if facts.get("draft_unavailable"):
            groundedness["skipped"] = "no model draft"
        elif not (citations.passed and numbers.passed) and not state.get("revisions"):
            groundedness["skipped"] = "deterministic checks failed; revising first"
        else:
            groundedness, llm_calls = self._judge(draft, retrieved, results, facts)

        problems = []
        if not schema_ok:
            problems.append(f"schema: {schema_error}")
        problems += citations.problems() + numbers.problems()
        score = groundedness.get("score")
        if score is not None and score < self.s.groundedness_threshold:
            unsupported = [v["index"] for v in groundedness["verdicts"] if not v["supported"]]
            problems.append(
                f"groundedness {score:.2f} below {self.s.groundedness_threshold}; "
                f"unsupported claims: {unsupported}"
            )
        verified = (
            schema_ok
            and citations.passed
            and numbers.passed
            and score is not None
            and float(score) >= self.s.groundedness_threshold
        )
        checks.update(
            schema={"passed": schema_ok, "error": schema_error},
            citations=citations.to_dict(),
            numbers=numbers.to_dict(),
            groundedness=groundedness,
            problems=problems,
            passed=verified,
        )
        return {
            "checks": checks,
            "llm_calls": llm_calls,
            "events": [_event("verify", "checks done", passed=verified, problems=len(problems))],
        }

    def _judge(
        self,
        draft: dict[str, Any],
        retrieved: list[dict[str, Any]],
        results: list[dict[str, Any]],
        facts: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        by_id = {c["id"]: c["content"] for c in retrieved}
        by_tool = {r["tool"]: r["output"] for r in results if r["ok"]}
        claims = []
        for reason in draft.get("reasons", []):
            evidence = [
                f"[{cid}] {by_id[cid]}" for cid in reason.get("citations", []) if cid in by_id
            ]
            evidence += [f"[{t}] {by_tool[t]}" for t in reason.get("tool_refs", []) if t in by_tool]
            if reason.get("tool_refs"):
                evidence.append(f"[computed facts] {_facts_for_model(facts)}")
            claims.append({"claim": reason["claim"], "evidence": "\n".join(evidence)})
        try:
            result = self.d.llm.structured(
                Groundedness,
                prompts.JUDGE_SYSTEM,
                prompts.judge_user(claims),
                purpose="judge",
                avoid_provider=facts.get("draft_provider"),
            )
        except LLMUnavailableError as exc:
            return (
                {"score": None, "skipped": "judge unavailable", "verdicts": []},
                [{"purpose": "judge", "ok": False, "error": str(exc)[:300]}],
            )
        verdicts = {v.index: v for v in result.value.verdicts if 0 <= v.index < len(claims)}
        # A claim the judge did not rule on counts as unsupported.
        rows = [
            {
                "index": i,
                "supported": bool(verdicts[i].supported) if i in verdicts else False,
                "explanation": verdicts[i].explanation if i in verdicts else "no verdict",
            }
            for i in range(len(claims))
        ]
        supported = sum(1 for i in range(len(claims)) if i in verdicts and verdicts[i].supported)
        score = supported / len(claims) if claims else 0.0
        return (
            {
                "score": round(score, 3),
                "skipped": None,
                "verdicts": rows,
                "judge": f"{result.call.provider}/{result.call.model}",
            },
            [c.to_dict() for c in result.calls],
        )

    def revise(self, state: AgentState) -> dict[str, Any]:
        return {
            "revisions": state.get("revisions", 0) + 1,
            "events": [
                _event("revise", "sending draft back", problems=state["checks"]["problems"])
            ],
        }

    # ---- route ------------------------------------------------------------------------------
    def route(self, state: AgentState) -> dict[str, Any]:
        draft = state.get("draft") or {}
        facts = state.get("facts", {})
        checks = state.get("checks", {})
        rec = draft.get("recommendation")
        reasons: list[str] = []

        if checks.get("abstain", {}).get("triggered"):
            reasons.append("not enough information in the knowledge base (abstain rule)")
        if facts.get("draft_unavailable"):
            reasons.append(f"no model draft: {facts['draft_unavailable']}")
        elif not checks.get("passed", False) and not checks.get("abstain", {}).get("triggered"):
            if checks.get("groundedness", {}).get("score") is None:
                reasons.append("the draft could not be fully verified")
            reasons += [f"check failed: {p}" for p in checks.get("problems", [])]
        if facts.get("over_auto_limit"):
            reasons.append(
                f"amount {facts['amount_eur']:,.2f} EUR is above the automatic approval limit "
                f"of {self.s.auto_approval_limit_eur:,.0f} EUR"
            )
        if facts.get("amount_eur") is None:
            reasons.append("the amount in EUR could not be established")
        risk = facts.get("vendor_risk")
        if risk in ("medium", "high"):
            reasons.append(f"vendor risk is {risk}")
        if risk == "unknown" or facts.get("vendor_requires_onboarding"):
            reasons.append("vendor is not on the approved list and needs onboarding")
        if facts.get("failed_tools"):
            reasons.append(f"tools failed: {', '.join(facts['failed_tools'])}")
        if facts.get("input_injection_flags"):
            reasons.append("the request text contains instruction-like content")
        if state.get("blocked_chunks"):
            reasons.append("retrieved sources contained instruction-like content and were removed")
        if rec in ("needs_more_info", "escalate"):
            reasons.append(f"the assistant recommends {rec.replace('_', ' ')}")
        if rec == "approve":
            if facts.get("vendor_status") == "blocked":
                reasons.append("recommendation contradicts policy: the vendor is blocked")
            if facts.get("budget_sufficient") is False:
                reasons.append("recommendation contradicts policy: the budget is insufficient")
        if total_tokens_from(state) > self.s.max_tokens_per_run:
            reasons.append("token budget exceeded")

        mode = "human" if reasons else "auto"
        return {
            "route": {"mode": mode, "reasons": reasons},
            "events": [_event("route", f"routed to {mode}", reasons=reasons)],
        }

    # ---- human review (interrupt) -----------------------------------------------------------
    def human_review(self, state: AgentState) -> dict[str, Any]:
        answer = interrupt(
            {
                "kind": "review",
                "draft": state.get("draft"),
                "reasons": state.get("route", {}).get("reasons", []),
                "checks": state.get("checks", {}),
                "facts": state.get("facts", {}),
                "spec": state.get("spec", {}),
                "sources": _sources_for_review(state),
                "tool_results": _tools_for_review(state),
                "create_po": state.get("create_po", False),
                "allowed_actions": ["approve", "edit", "reject"],
            }
        )
        action = answer.get("action")
        reviewer = str(answer.get("reviewer") or "reviewer")
        review = {
            "kind": "review",
            "action": action,
            "reviewer": reviewer,
            "comment": answer.get("comment", ""),
            "at": _now(),
            "original_recommendation": (state.get("draft") or {}).get("recommendation"),
        }
        if action == "edit":
            try:
                edited = Decision.model_validate(answer.get("decision")).model_dump()
            except ValidationError as exc:
                # Treat an invalid edit as no decision; the run stays paused on the next review.
                return {
                    "review": None,
                    "events": [_event("human_review", "edit rejected", error=str(exc)[:300])],
                }
            return {
                "draft": edited,
                "review": review,
                "events": [_event("human_review", "edited", by=reviewer)],
            }
        if action == "reject":
            return {
                "review": review,
                "status": "rejected",
                "events": [_event("human_review", "rejected", by=reviewer)],
            }
        return {"review": review, "events": [_event("human_review", "approved", by=reviewer)]}

    def confirm_po(self, state: AgentState) -> dict[str, Any]:
        answer = interrupt(
            {
                "kind": "confirm_purchase_order",
                "draft": state.get("draft"),
                "purchase_order": self._po_args(state),
                "spec": state.get("spec", {}),
                "facts": state.get("facts", {}),
                "checks": state.get("checks", {}),
                "sources": _sources_for_review(state),
                "tool_results": _tools_for_review(state),
                "reasons": ["creating a purchase order commits funds and always needs a person"],
                "allowed_actions": ["approve", "reject"],
            }
        )
        review = {
            "kind": "confirm_purchase_order",
            "action": answer.get("action"),
            "reviewer": str(answer.get("reviewer") or "reviewer"),
            "comment": answer.get("comment", ""),
            "at": _now(),
        }
        return {"review": review, "events": [_event("confirm_po", str(answer.get("action")))]}

    # ---- create purchase order --------------------------------------------------------------
    def _po_args(self, state: AgentState) -> dict[str, Any]:
        spec, facts = state["spec"], state.get("facts", {})
        return {
            "idempotency_key": f"{state['run_id']}:po",
            "vendor": facts.get("vendor_name") or spec["vendor"],
            "item": spec["item"],
            "quantity": spec["quantity"],
            "amount": spec["amount"],
            "currency": spec["currency"],
            "amount_eur": facts.get("amount_eur"),
            "cost_center": spec["cost_center"],
            "requester": spec["requester"],
        }

    def create_po(self, state: AgentState) -> dict[str, Any]:
        review = state.get("review") or {}
        approval = Approval(
            approved_by=review.get("reviewer", "unknown"),
            approval_id=f"{state['run_id']}:{review.get('at', '')}",
        )
        ctx = ToolContext(settings=self.s, run_id=state["run_id"], approval=approval)
        outcome = self.d.runner.call("create_purchase_order", self._po_args(state), ctx)
        return {
            "purchase_order": outcome.model_dump(mode="json"),
            "events": [_event("create_po", "purchase order", ok=outcome.ok)],
        }

    # ---- finalize ---------------------------------------------------------------------------
    def finalize(self, state: AgentState) -> dict[str, Any]:
        status = state.get("status")
        if status not in ("rejected",):
            status = "completed"
        draft = state.get("draft")
        cited = {c for r in (draft or {}).get("reasons", []) for c in r.get("citations", [])}
        result = {
            "run_id": state["run_id"],
            "status": status,
            "decision": draft,
            "request": state.get("spec"),
            "sources": [
                {k: c[k] for k in ("id", "title", "section", "source", "similarity")}
                for c in state.get("retrieved", [])
                if c["id"] in cited
            ],
            "tool_results": [
                {k: r[k] for k in ("tool", "ok", "args", "output", "error")}
                for r in state.get("tool_results", [])
            ],
            "facts": state.get("facts", {}),
            "checks": state.get("checks", {}),
            "route": state.get("route"),
            "review": state.get("review"),
            "purchase_order": state.get("purchase_order"),
            "usage": usage_summary(state),
        }
        return {"status": status, "result": result, "events": [_event("finalize", status)]}


def _sources_for_review(state: AgentState) -> list[dict[str, Any]]:
    keys = ("id", "title", "section", "source", "similarity", "content")
    return [{k: c[k] for k in keys} for c in state.get("retrieved", [])]


def _tools_for_review(state: AgentState) -> list[dict[str, Any]]:
    keys = ("tool", "ok", "args", "output", "error")
    return [{k: r[k] for k in keys} for r in state.get("tool_results", [])]


def _facts_for_model(facts: dict[str, Any]) -> dict[str, Any]:
    hidden = {"input_injection_flags", "draft_provider", "draft_unavailable"}
    return {k: v for k, v in facts.items() if k not in hidden}


def total_tokens_from(state: AgentState) -> int:
    return sum(
        int(c.get("input_tokens", 0)) + int(c.get("output_tokens", 0))
        for c in state.get("llm_calls", [])
    )


def usage_summary(state: AgentState) -> dict[str, Any]:
    calls = state.get("llm_calls", [])
    return {
        "llm_calls": len(calls),
        "llm_failures": sum(1 for c in calls if not c.get("ok", False)),
        "tokens": total_tokens_from(state),
        "providers": sorted({f"{c['provider']}/{c['model']}" for c in calls if c.get("ok")}),
        "tool_steps": state.get("steps_used", 0),
    }


__all__ = ["Deps", "Nodes", "missing_fields", "total_tokens"]
