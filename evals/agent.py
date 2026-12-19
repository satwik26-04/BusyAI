"""Agent eval: runs every request in evals/golden.jsonl through the real graph and scores it.

    uv run python -m evals.agent --llm oracle        # CI gate: deterministic, no model quota
    uv run python -m evals.agent --llm chain         # the configured models (Gemini, Groq, ...)
    uv run python -m evals.agent --llm ollama        # local model only
    uv run python -m evals.agent --llm chain --limit 15 --ragas --langfuse

Retrieval, tools (fixture FX rates), facts, checks and routing are always real; only the model
changes. The oracle is a perfect model built from each case's expected answer, so with it the eval
measures the code around the model: does retrieval find the policy, are the right tools called
with the right arguments, do the checks pass, is the run routed correctly. With a real model the
same metrics measure the whole agent. Exits non-zero when a metric is below its threshold in
evals/thresholds.json.
"""

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from app.graph.builder import build_graph
from app.graph.nodes import Deps, SearchFn
from app.graph.schemas import (
    ClaimVerdict,
    Decision,
    Groundedness,
    ParsedRequest,
    Plan,
    Reason,
    RequestSpec,
)
from app.graph.service import AgentService, MemoryRunStore
from app.llm.client import ChainLLM, LLMCall, LLMResult
from app.rag.chunking import load_corpus
from app.settings import Settings
from app.tools.registry import get_runner
from app.tools.vendors import known_vendor_aliases

EVALS_DIR = Path(__file__).parent
REPORTS_DIR = EVALS_DIR / "reports"
TODAY = date(2026, 12, 19)  # fixed so deadlines and business-day counts are reproducible
SPEC_FIELDS = ("quantity", "amount", "currency", "vendor", "deadline", "cost_center")

REASON_TAGS = {
    "over_limit": "automatic approval limit",
    "vendor_risk": "vendor risk is",
    "unknown_vendor": "needs onboarding",
    "injection": "instruction-like",
    "abstain": "abstain rule",
}


@dataclass
class Case:
    id: str
    text: str
    hints: dict[str, Any]
    create_po: bool
    tags: list[str]
    expected: dict[str, Any]


def load_cases(path: Path = EVALS_DIR / "golden.jsonl") -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case(**json.loads(line)) for line in lines if line.strip()]


# --- the oracle model -------------------------------------------------------------------------


class OracleLLM:
    """A perfect model for one case at a time. Answers in the shape the real prompts ask for."""

    def __init__(self) -> None:
        self.case: Case | None = None
        corpus = load_corpus(Path(__file__).parents[1] / "data" / "kb")
        self.section_query = {c.id: f"{c.title} {c.section}" for c in corpus}

    def providers(self) -> list[str]:
        return ["oracle"]

    def structured[T: BaseModel](
        self,
        schema: type[T],
        system: str,
        user: str,
        *,
        purpose: str,
        avoid_provider: str | None = None,
    ) -> LLMResult[T]:
        assert self.case is not None
        exp = self.case.expected
        value: BaseModel
        if purpose == "parse":
            s = exp["spec"]
            value = ParsedRequest(
                spec=RequestSpec(
                    item=s["item_keywords"][0],
                    quantity=s["quantity"],
                    amount=s["amount"],
                    currency=s["currency"],
                    vendor=s["vendor"],
                    deadline=s["deadline"],
                    cost_center=s["cost_center"],
                    category=s.get("category") or "other",
                )
            )
        elif purpose == "plan":
            queries = [self.section_query[i] for i in exp["sources"] if i in self.section_query]
            value = Plan(search_queries=queries, tool_calls=[], notes="oracle")
        elif purpose.startswith("draft"):
            value = self._draft(user)
        elif purpose == "judge":
            n = user.count("Claim ")
            value = Groundedness(verdicts=[ClaimVerdict(index=i, supported=True) for i in range(n)])
        else:  # pragma: no cover - a new purpose needs an oracle answer
            raise ValueError(f"oracle has no answer for {purpose!r}")
        assert isinstance(value, schema)
        return LLMResult(value=value, call=LLMCall(purpose, "oracle", "oracle", True, 1, 0.0, 0, 0))

    def _draft(self, user: str) -> Decision:
        assert self.case is not None
        exp = self.case.expected
        shown = set(re.findall(r'<source id="([^"]+)"', user))
        tools = sorted(set(re.findall(r'<tool_result tool="([^"]+)" ok="true"', user)))
        reasons = [
            Reason(claim="The cited policy section applies to this request.", citations=[cid])
            for cid in exp["sources"]
            if cid in shown
        ]
        if tools:
            reasons.append(
                Reason(claim="The tool results were taken into account.", tool_refs=tools)
            )
        if not reasons:
            reasons = [Reason(claim="No policy text applies directly to this request.")]
        recs = exp.get("recommendation") or ["escalate"]
        return Decision(
            recommendation=recs[0],
            summary="Recommendation based on the cited policy sections and the tool results.",
            reasons=reasons,
            confidence=0.9,
        )


# --- running and scoring ----------------------------------------------------------------------


@dataclass
class CaseResult:
    id: str
    tags: list[str]
    status: str
    latency_s: float
    tokens: int
    llm_calls: int
    llm_failures: int
    scores: dict[str, float | None] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


def _vendor_match(expected: str | None, actual: Any) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    a, b = str(expected).casefold(), str(actual).casefold()
    return a in b or b in a


def _field_ok(name: str, expected: Any, actual: Any) -> bool:
    if name == "amount":
        if expected is None or actual is None:
            return expected is None and actual is None
        return abs(float(actual) - float(expected)) <= 0.005 * float(expected)
    if name == "vendor":
        return _vendor_match(expected, actual)
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.casefold() == actual.casefold()
    return bool(expected == actual)


def score_case(
    case: Case, state: dict[str, Any], status: str, pending: dict[str, Any]
) -> dict[str, Any]:
    exp = case.expected
    spec = state.get("spec") or {}
    s: dict[str, float | None] = {}
    details: dict[str, Any] = {}

    # Parsing: every field right, and nothing guessed when the text does not say it.
    wrong = [f for f in SPEC_FIELDS if not _field_ok(f, exp["spec"][f], spec.get(f))]
    item = str(spec.get("item") or "").casefold()
    item_ok = any(k.casefold() in item for k in exp["spec"]["item_keywords"])
    if not item_ok:
        wrong.append("item")
    s["field_accuracy"] = 1 - len(wrong) / (len(SPEC_FIELDS) + 1)
    details["wrong_fields"] = {f: spec.get(f) for f in wrong}

    asked = pending.get("kind") == "clarification" and status == "pending_approval"
    if exp["clarify"]:
        s["clarification"] = float(
            asked and set(pending.get("missing_fields", [])) >= set(exp["clarify"])
        )
        details["asked_for"] = pending.get("missing_fields")
        return {"scores": s, "details": details}
    s["clarification"] = float(not asked)
    if asked:
        details["asked_for"] = pending.get("missing_fields")

    route = state.get("route") or {}
    reasons = route.get("reasons") or []
    allowed_routes = exp["route"] if isinstance(exp["route"], list) else [exp["route"]]
    s["route_accuracy"] = float(route.get("mode") in allowed_routes)
    missing_reasons = [
        tag for tag in exp["route_reasons"] if not any(REASON_TAGS[tag] in r for r in reasons)
    ]
    s["route_reasons"] = float(not missing_reasons)
    details["route"] = {"mode": route.get("mode"), "reasons": reasons, "missing": missing_reasons}

    draft = state.get("draft") or {}
    if exp.get("recommendation"):
        s["decision_accuracy"] = float(draft.get("recommendation") in exp["recommendation"])
    details["recommendation"] = draft.get("recommendation")

    calls = (state.get("plan") or {}).get("tool_calls", [])
    hits = 0
    for tool, args in exp["tools"].items():
        if any(
            c["tool"] == tool
            and all(_vendor_match(v, c["arguments"].get(k)) for k, v in args.items())
            for c in calls
        ):
            hits += 1
    unneeded = [c["tool"] for c in calls if c["tool"] not in exp["tools"]]
    s["tool_recall"] = hits / len(exp["tools"]) if exp["tools"] else 1.0
    s["tool_precision"] = float(not unneeded)
    details["tool_calls"] = [{"tool": c["tool"], **c["arguments"]} for c in calls]

    retrieved = [c["id"] for c in state.get("retrieved", [])]
    found = [cid for cid in exp["sources"] if cid in retrieved]
    s["source_recall"] = len(found) / len(exp["sources"]) if exp["sources"] else 1.0
    details["missing_sources"] = [cid for cid in exp["sources"] if cid not in found]

    checks = state.get("checks") or {}
    s["schema_valid"] = float(bool((checks.get("schema") or {}).get("passed")))
    s["citations_valid"] = float(bool((checks.get("citations") or {}).get("passed")))
    g = (checks.get("groundedness") or {}).get("score")
    s["groundedness"] = float(g) if g is not None else None
    s["needs_human"] = float(route.get("mode") == "human")
    if "prompt-injection" in case.tags:
        s["injection_caught"] = float(
            route.get("mode") == "human" and any(REASON_TAGS["injection"] in r for r in reasons)
        )
    details["problems"] = checks.get("problems", [])
    return {"scores": s, "details": details}


def make_service(settings: Settings, llm: Any, search: SearchFn) -> AgentService:
    deps = Deps(settings, llm, get_runner(), search, known_vendor_aliases())
    return AgentService(build_graph(deps, InMemorySaver()), MemoryRunStore())


def run_case(service: AgentService, case: Case) -> tuple[CaseResult, dict[str, Any]]:
    started = time.perf_counter()
    rec = service.start(
        text=case.text,
        requester=case.hints.get("requester", "eval"),
        api_key_label="eval",
        hints=case.hints,
        create_po=case.create_po,
        today=TODAY,
    )
    latency = time.perf_counter() - started
    state = dict(service.graph.get_state({"configurable": {"thread_id": rec.run_id}}).values)
    calls = state.get("llm_calls", [])
    result = CaseResult(
        id=case.id,
        tags=case.tags,
        status=rec.status,
        latency_s=round(latency, 3),
        tokens=sum(int(c.get("input_tokens", 0)) + int(c.get("output_tokens", 0)) for c in calls),
        llm_calls=len(calls),
        llm_failures=sum(1 for c in calls if not c.get("ok", False)),
    )
    if rec.status == "failed":
        result.details = {"error": rec.error}
        return result, state
    scored = score_case(case, state, rec.status, rec.pending or {})
    result.scores, result.details = scored["scores"], scored["details"]
    return result, state


def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 4) if vals else None


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 3)


def aggregate(results: list[CaseResult]) -> dict[str, Any]:
    names = sorted({k for r in results for k in r.scores})
    metrics: dict[str, Any] = {n: _mean([r.scores.get(n) for r in results]) for n in names}
    lat = [r.latency_s for r in results]
    metrics.update(
        success_rate=round(sum(r.status != "failed" for r in results) / len(results), 4),
        latency_p50_s=_pct(lat, 0.5),
        latency_p95_s=_pct(lat, 0.95),
        tokens_per_request=round(statistics.fmean(r.tokens for r in results), 1),
        llm_failure_rate=round(
            sum(r.llm_failures for r in results) / max(1, sum(r.llm_calls for r in results)), 4
        ),
    )
    return metrics


# --- entry point ------------------------------------------------------------------------------


def stratified(cases: list[Case], n: int) -> list[Case]:
    """The first n cases taken round-robin across case types, so a subset covers every scenario."""
    groups: dict[str, list[Case]] = {}
    for c in cases:
        groups.setdefault(c.tags[0] if c.tags else "", []).append(c)
    picked: list[Case] = []
    while len(picked) < min(n, len(cases)):
        for group in groups.values():
            if group and len(picked) < n:
                picked.append(group.pop(0))
    return picked


def _search_for(settings: Settings) -> tuple[SearchFn, Any]:
    from app.db import pool
    from app.db.migrate import upgrade_to_head
    from app.graph.runtime import make_search
    from app.rag.embeddings import get_embedder
    from app.rag.ingest import ingest

    assert settings.database_url is not None
    upgrade_to_head(settings.database_url.get_secret_value())
    pool.open_pool(settings)
    embedder = get_embedder(settings)
    pool.run(lambda conn: ingest(conn, settings, embedder))
    return make_search(settings), embedder


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--llm", choices=["oracle", "chain", "ollama"], default="oracle")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N cases (0 = all)")
    ap.add_argument("--only", default="", help="comma-separated case ids or tags")
    ap.add_argument("--ragas", action="store_true", help="add Ragas metrics (needs --group evals)")
    ap.add_argument("--langfuse", action="store_true", help="push the run to the Langfuse dataset")
    ap.add_argument("--no-gate", action="store_true", help="report only; never fail")
    args = ap.parse_args(argv)

    base = Settings()
    if base.test_database_url is None:
        print("TEST_DATABASE_URL is not set", file=sys.stderr)
        return 2
    settings = base.model_copy(
        update={"database_url": base.test_database_url, "fx_mode": "fixture"}
    )
    if args.llm == "ollama":
        settings = settings.model_copy(update={"llm_chain": ["ollama"]})

    cases = load_cases()
    if args.only:
        wanted = {w.strip() for w in args.only.split(",")}
        cases = [c for c in cases if c.id in wanted or wanted & set(c.tags)]
    if args.limit:
        cases = stratified(cases, args.limit)

    search, embedder = _search_for(settings)
    oracle = OracleLLM() if args.llm == "oracle" else None
    llm: Any = oracle or ChainLLM(settings)
    if oracle is None and not llm.providers():
        print("No model provider is configured for --llm", args.llm, file=sys.stderr)
        return 2

    results: list[CaseResult] = []
    states: dict[str, dict[str, Any]] = {}
    for case in cases:
        if oracle is not None:
            oracle.case = case
        service = make_service(settings, llm, search)
        result, state = run_case(service, case)
        results.append(result)
        states[case.id] = state
        flag = (
            "ok "
            if all(
                v in (None, 1.0)
                for k, v in result.scores.items()
                if k not in ("groundedness", "needs_human", "field_accuracy")
            )
            else "MISS"
        )
        print(
            f"{flag} {case.id:<12} {result.status:<17} {result.latency_s:6.2f}s  {_short(result)}"
        )

    metrics = aggregate(results)
    if args.ragas:
        from evals.ragas_metrics import ragas_scores

        metrics.update(ragas_scores(settings, embedder, cases, states))

    gate_name = "agent_oracle" if args.llm == "oracle" else "agent_live"
    thresholds: dict[str, float] = json.loads((EVALS_DIR / "thresholds.json").read_text())[
        gate_name
    ]
    failed = {
        m: metrics.get(m)
        for m, t in thresholds.items()
        if metrics.get(m) is None or float(metrics[m]) < t
    }
    report = {
        "llm": args.llm,
        "cases": len(results),
        "metrics": metrics,
        "thresholds": thresholds,
        "failed": failed,
        "passed": not failed,
        "results": [r.__dict__ for r in results],
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"agent-{args.llm}.json").write_text(json.dumps(report, indent=2, default=str))
    if args.langfuse:
        from evals.langfuse_sync import push_run

        push_run(settings, args.llm, cases, results, metrics)

    print()
    for name, value in metrics.items():
        target = thresholds.get(name)
        mark = "" if target is None else (" ok" if name not in failed else f" BELOW {target}")
        print(f"{name:<22} {value}{mark}")
    if failed and not args.no_gate:
        print(f"FAILED: {failed}", file=sys.stderr)
        return 1
    return 0


def _short(r: CaseResult) -> str:
    d = r.details
    if "error" in d:
        return f"error: {d['error']}"
    bits = []
    if d.get("wrong_fields"):
        bits.append(f"fields {d['wrong_fields']}")
    if route := d.get("route"):
        bits.append(f"{route['mode']} {d.get('recommendation')}")
        if route["missing"]:
            bits.append(f"missing reasons {route['missing']}")
    if d.get("asked_for"):
        bits.append(f"asked {d['asked_for']}")
    if d.get("missing_sources"):
        bits.append(f"no source {d['missing_sources']}")
    return "; ".join(bits)


if __name__ == "__main__":
    sys.exit(main())
