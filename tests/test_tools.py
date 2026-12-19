import threading
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.settings import Settings
from app.tools import fx
from app.tools.base import Approval, ToolContext, ToolError, ToolRunner, ToolSpec
from app.tools.registry import ALL_TOOLS


@pytest.fixture
def ctx(settings: Settings) -> ToolContext:
    settings.fx_mode = "fixture"
    return ToolContext(settings=settings, run_id="test-run")


@pytest.fixture
def runner() -> ToolRunner:
    return ToolRunner(ALL_TOOLS, backoff_s=0)


# --- convert_currency -------------------------------------------------------------------------


def test_fx_fixture_converts_to_eur(runner: ToolRunner, ctx: ToolContext) -> None:
    out = runner.call("convert_currency", {"amount": 1080, "from_currency": "usd"}, ctx)
    assert out.ok, out.error
    assert out.output is not None
    assert out.output["converted_amount"] == 1000.0
    assert out.output["to_currency"] == "EUR"
    assert out.output["source"] == "fixture"


def test_fx_cross_rate_and_identity(runner: ToolRunner, ctx: ToolContext) -> None:
    gbp = runner.call(
        "convert_currency", {"amount": 86, "from_currency": "GBP", "to_currency": "USD"}, ctx
    )
    assert gbp.output is not None and gbp.output["converted_amount"] == 108.0
    same = runner.call("convert_currency", {"amount": 5, "from_currency": "EUR"}, ctx)
    assert same.output is not None and same.output["rate"] == 1.0


def test_fx_rejects_bad_input(runner: ToolRunner, ctx: ToolContext) -> None:
    out = runner.call("convert_currency", {"amount": -1, "from_currency": "EURO"}, ctx)
    assert not out.ok
    assert out.error_type == "invalid_arguments"
    assert "amount" in (out.error or "") and "from_currency" in (out.error or "")


def _fake_get(status: int, body: dict[str, Any] | None = None) -> Any:
    calls = {"n": 0}

    def get(url: str, **kwargs: Any) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(status, json=body or {}, request=httpx.Request("GET", url))

    get.calls = calls  # type: ignore[attr-defined]
    return get


def test_fx_live_parses_frankfurter(
    runner: ToolRunner, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx.settings.fx_mode = "live"
    fx._cache.clear()
    fake = _fake_get(200, {"base": "USD", "date": "2026-12-18", "rates": {"EUR": 0.9}})
    monkeypatch.setattr(httpx, "get", fake)
    out = runner.call("convert_currency", {"amount": 100, "from_currency": "USD"}, ctx)
    assert out.ok and out.output is not None
    assert out.output["converted_amount"] == 90.0
    assert out.output["source"] == "ecb-frankfurter"
    runner.call("convert_currency", {"amount": 5, "from_currency": "USD"}, ctx)
    assert fake.calls["n"] == 1  # second call served from the cache


def test_fx_live_retries_server_errors_then_gives_up(
    runner: ToolRunner, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx.settings.fx_mode = "live"
    fx._cache.clear()
    fake = _fake_get(503)
    monkeypatch.setattr(httpx, "get", fake)
    out = runner.call("convert_currency", {"amount": 100, "from_currency": "CHF"}, ctx)
    assert not out.ok
    assert out.attempts == 3  # 1 try + 2 retries for read-only tools
    assert fake.calls["n"] == 3


def test_fx_live_does_not_retry_unsupported_pair(
    runner: ToolRunner, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx.settings.fx_mode = "live"
    fx._cache.clear()
    monkeypatch.setattr(httpx, "get", _fake_get(404))
    out = runner.call("convert_currency", {"amount": 1, "from_currency": "XXX"}, ctx)
    assert not out.ok and out.attempts == 1


# --- get_budget -------------------------------------------------------------------------------


def test_budget_lookup(runner: ToolRunner, ctx: ToolContext) -> None:
    out = runner.call("get_budget", {"cost_center": " cc-1002 "}, ctx)
    assert out.ok and out.output is not None
    assert out.output["cost_center"] == "CC-1002"
    assert out.output["remaining"] == 310000 - 255400 - 12600


def test_budget_unknown_cost_center(runner: ToolRunner, ctx: ToolContext) -> None:
    out = runner.call("get_budget", {"cost_center": "CC-9999"}, ctx)
    assert not out.ok
    assert out.error_type == "not_found"
    assert "CC-1001" in (out.error or "")


# --- check_vendor_risk ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected", "status", "risk"),
    [
        ("Altora Systems", "Altora Systems", "approved", "low"),
        ("altora systems b.v.", "Altora Systems", "approved", "low"),
        ("Altora Sytems", "Altora Systems", "approved", "low"),  # typo
        ("Nova Byte", "NovaByte Hardware", "approved", "medium"),
        ("Redmark Logistics S.R.L.", "Redmark Logistics", "blocked", "blocked"),
    ],
)
def test_vendor_matching(
    runner: ToolRunner, ctx: ToolContext, name: str, expected: str, status: str, risk: str
) -> None:
    out = runner.call("check_vendor_risk", {"vendor_name": name}, ctx)
    assert out.ok and out.output is not None
    assert out.output["name"] == expected
    assert out.output["status"] == status
    assert out.output["risk_rating"] == risk


@pytest.mark.parametrize("name", ["Zenith Gadgets", "Altora Cloud Services", "Vendor X"])
def test_unknown_vendor_is_never_guessed(runner: ToolRunner, ctx: ToolContext, name: str) -> None:
    out = runner.call("check_vendor_risk", {"vendor_name": name}, ctx)
    assert out.ok and out.output is not None
    assert out.output["matched"] is False
    assert out.output["status"] == "unknown"
    assert out.output["requires_onboarding"] is True


# --- create_purchase_order guard --------------------------------------------------------------


def test_purchase_order_needs_approval(runner: ToolRunner, ctx: ToolContext) -> None:
    out = runner.call("create_purchase_order", {"idempotency_key": "x" * 10}, ctx)
    assert not out.ok
    assert out.error_type == "approval_required"


# --- runner: timeouts, retries, circuit breaker -----------------------------------------------


class In(BaseModel):
    x: int = 0


class Out(BaseModel):
    y: int


def _spec(fn: Any, **kw: Any) -> ToolSpec[In, Out]:
    return ToolSpec(
        name=kw.pop("name", "t"),
        description="test",
        input_model=In,
        output_model=Out,
        fn=fn,
        **kw,
    )


def test_timeout_is_enforced(ctx: ToolContext) -> None:
    release = threading.Event()

    def slow(args: In, c: ToolContext) -> Out:
        release.wait(5)
        return Out(y=1)

    r = ToolRunner([_spec(slow, timeout_s=0.05)], read_only_retries=0, backoff_s=0)
    started = time.perf_counter()
    out = r.call("t", {}, ctx)
    release.set()
    assert not out.ok and out.error_type == "timeout"
    assert time.perf_counter() - started < 1


def test_side_effect_tools_are_not_retried(ctx: ToolContext) -> None:
    calls = []

    def flaky(args: In, c: ToolContext) -> Out:
        calls.append(1)
        raise ToolError("boom", retryable=True)

    r = ToolRunner([_spec(flaky, read_only=False)], backoff_s=0)
    out = r.call("t", {}, ctx)
    assert not out.ok and len(calls) == 1


def test_retry_then_success(ctx: ToolContext) -> None:
    calls = []

    def flaky(args: In, c: ToolContext) -> Out:
        calls.append(1)
        if len(calls) < 3:
            raise ToolError("blip", retryable=True)
        return Out(y=args.x + 1)

    r = ToolRunner([_spec(flaky)], backoff_s=0)
    out = r.call("t", {"x": 1}, ctx)
    assert out.ok and out.output == {"y": 2} and out.attempts == 3


def test_circuit_breaker_opens_after_consecutive_failures(ctx: ToolContext) -> None:
    calls = []

    def down(args: In, c: ToolContext) -> Out:
        calls.append(1)
        raise ToolError("down", retryable=True)

    r = ToolRunner(
        [_spec(down)], read_only_retries=0, breaker_threshold=5, breaker_reset_s=60, backoff_s=0
    )
    for _ in range(5):
        assert r.call("t", {}, ctx).error_type == "tool_error"
    blocked = r.call("t", {}, ctx)
    assert blocked.error_type == "circuit_open"
    assert len(calls) == 5  # the open breaker short-circuits without calling the tool


def test_breaker_half_opens_and_recovers(ctx: ToolContext) -> None:
    state = {"fail": True}

    def maybe(args: In, c: ToolContext) -> Out:
        if state["fail"]:
            raise ToolError("down", retryable=True)
        return Out(y=0)

    r = ToolRunner(
        [_spec(maybe)], read_only_retries=0, breaker_threshold=2, breaker_reset_s=0.05, backoff_s=0
    )
    r.call("t", {}, ctx)
    r.call("t", {}, ctx)
    assert r.call("t", {}, ctx).error_type == "circuit_open"
    time.sleep(0.2)  # comfortably past the 0.05 s reset, even with coarse timers
    state["fail"] = False
    assert r.call("t", {}, ctx).ok
    assert r.breakers["t"].state() == "closed"


def test_crash_is_reported_not_raised(ctx: ToolContext) -> None:
    def crash(args: In, c: ToolContext) -> Out:
        raise KeyError("secret detail")

    out = ToolRunner([_spec(crash)], backoff_s=0).call("t", {}, ctx)
    assert not out.ok and out.error_type == "internal_error"
    assert "secret detail" not in (out.error or "")


def test_unknown_tool(runner: ToolRunner, ctx: ToolContext) -> None:
    assert runner.call("rm_rf", {}, ctx).error_type == "unknown_tool"


def test_schemas_flag_side_effect_tool(runner: ToolRunner) -> None:
    flags = {s["name"]: s["requires_human_approval"] for s in runner.schemas()}
    assert flags == {
        "convert_currency": False,
        "get_budget": False,
        "check_vendor_risk": False,
        "create_purchase_order": True,
    }


def test_approval_passes_runner_guard(runner: ToolRunner, ctx: ToolContext) -> None:
    ctx.approval = Approval(approved_by="reviewer", approval_id="a1")
    out = runner.call("create_purchase_order", {"idempotency_key": "short"}, ctx)
    assert out.error_type == "invalid_arguments"  # got past the approval guard


# --- internal HTTP routes ---------------------------------------------------------------------


def test_internal_routes(client: TestClient, settings: Settings) -> None:
    settings.fx_mode = "fixture"
    body = client.get("/internal/budgets/CC-2001").json()
    assert body["ok"] and body["output"]["remaining"] == 8500
    body = client.get("/internal/vendors/risk", params={"name": "Kestrel"}).json()
    assert body["output"]["framework_agreement"] == "FA-2025-031"
    body = client.get("/internal/fx", params={"amount": 108, "from": "USD"}).json()
    assert body["output"]["converted_amount"] == 100.0
