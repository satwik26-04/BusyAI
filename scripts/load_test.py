"""Load test: a few dozen concurrent purchase requests through the whole service.

    uv run python -m scripts.load_test                        # local, against TEST_DATABASE_URL
    uv run python -m scripts.load_test --requests 60 --concurrency 12 --model-latency 1.5
    uv run python -m scripts.load_test --url https://busyai.onrender.com --api-key ... --requests 5

Local mode serves the real app (HTTP, auth, rate limiter, Postgres checkpointer and run store,
hybrid retrieval, tools, checks) in-process and replaces only the model with the eval oracle, which
sleeps for a simulated model latency on each call. So the numbers show what the service itself
sustains on the free Neon database, without spending model quota. Phase 2 checks the rate limiter:
a burst from one key must be cut off at exactly the configured limit.

Remote mode sends real requests to a deployed service; each costs model quota, so keep it small.
"""

import argparse
import asyncio
import copy
import json
import random
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from app.graph.prompts import defang
from app.graph.schemas import Plan
from app.llm.client import LLMCall, LLMResult
from evals.agent import Case, OracleLLM, load_cases

REPORT = Path(__file__).parents[1] / "evals" / "reports" / "load.json"


class ConcurrentOracle(OracleLLM):
    """The oracle for many runs at once: finds each call's case from the request text."""

    def __init__(self, cases: list[Case], latency_s: float) -> None:
        super().__init__()
        self.cases = cases
        self.latency_s = latency_s

    def structured[T: BaseModel](
        self,
        schema: type[T],
        system: str,
        user: str,
        *,
        purpose: str,
        avoid_provider: str | None = None,
    ) -> LLMResult[T]:
        if self.latency_s:
            time.sleep(self.latency_s * random.uniform(0.5, 1.5))  # noqa: S311
        if purpose == "plan":  # the plan prompt has no request text; policy steps suffice
            value = Plan(search_queries=[], tool_calls=[], notes="load test")
            assert isinstance(value, schema)
            return LLMResult(
                value=value, call=LLMCall(purpose, "oracle", "oracle", True, 1, 0, 0, 0)
            )
        found = next((c for c in self.cases if defang(c.text.strip()) in user), self.cases[0])
        clone = copy.copy(self)
        clone.case = found
        return OracleLLM.structured(clone, schema, system, user, purpose=purpose)


def _summary(latencies: list[float], codes: Counter[int], wall_s: float) -> dict[str, Any]:
    ordered = sorted(latencies)

    def pct(q: float) -> float:
        return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 3) if ordered else 0.0

    return {
        "requests": len(latencies),
        "status_codes": dict(sorted(codes.items())),
        "wall_s": round(wall_s, 2),
        "throughput_rps": round(len(latencies) / wall_s, 2) if wall_s else 0.0,
        "latency_mean_s": round(statistics.fmean(latencies), 3) if latencies else 0.0,
        "latency_p50_s": pct(0.5),
        "latency_p95_s": pct(0.95),
        "latency_max_s": round(max(latencies), 3) if latencies else 0.0,
    }


async def fire(
    base_url: str, api_key: str, bodies: list[dict[str, Any]], concurrency: int
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    codes: Counter[int] = Counter()
    statuses: Counter[str] = Counter()

    async with httpx.AsyncClient(base_url=base_url, timeout=300) as client:

        async def one(body: dict[str, Any]) -> None:
            async with sem:
                started = time.perf_counter()
                try:
                    r = await client.post("/requests", json=body, headers={"X-API-Key": api_key})
                    codes[r.status_code] += 1
                    if r.status_code in (200, 202):
                        statuses[r.json().get("status", "?")] += 1
                except httpx.HTTPError as exc:
                    codes[0] += 1
                    statuses[type(exc).__name__] += 1
                latencies.append(time.perf_counter() - started)

        started = time.perf_counter()
        await asyncio.gather(*(one(b) for b in bodies))
        wall = time.perf_counter() - started
    out = _summary(latencies, codes, wall)
    out["run_status"] = dict(statuses)
    return out


def bodies_for(cases: list[Case], n: int) -> list[dict[str, Any]]:
    return [
        {"text": c.text, "requester": c.hints.get("requester")}
        for c in (cases[i % len(cases)] for i in range(n))
    ]


def run_local(args: argparse.Namespace) -> dict[str, Any]:
    import uvicorn

    from app import ratelimit
    from app.db import pool
    from app.graph import runtime
    from app.graph.builder import build_graph
    from app.graph.checkpoint import PooledPostgresSaver
    from app.graph.nodes import Deps
    from app.graph.service import AgentService, PgRunStore
    from app.main import create_app
    from app.settings import Settings
    from app.tools.registry import get_runner
    from app.tools.vendors import known_vendor_aliases

    base = Settings()
    if base.test_database_url is None or not base.service_api_keys:
        raise SystemExit("TEST_DATABASE_URL and SERVICE_API_KEYS must be set in .env")
    settings = base.model_copy(
        update={
            "database_url": base.test_database_url,
            "fx_mode": "fixture",
            "preload_embeddings": True,
            "rate_limit_requests": "100000/minute",
            "log_level": "WARNING",
        }
    )
    api_key = settings.service_api_keys[0].get_secret_value()
    cases = [c for c in load_cases() if not c.expected["clarify"]]

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings),
            host="127.0.0.1",
            port=args.port,
            log_level="warning",
            loop="asyncio",
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{args.port}"
    for _ in range(120):
        try:
            if httpx.get(f"{base_url}/readyz", timeout=5).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(1)
    else:
        raise SystemExit("server did not become ready")

    saver = PooledPostgresSaver(pool.get_pool())
    llm = ConcurrentOracle(cases, args.model_latency)
    deps = Deps(settings, llm, get_runner(), runtime.make_search(settings), known_vendor_aliases())
    runtime._service = AgentService(build_graph(deps, saver), PgRunStore())

    try:
        print(
            f"phase 1: {args.requests} requests, concurrency {args.concurrency}, "
            f"simulated model latency {args.model_latency}s per call"
        )
        load = asyncio.run(
            fire(base_url, api_key, bodies_for(cases, args.requests), args.concurrency)
        )

        ratelimit._limits["requests"] = "10/minute"
        ratelimit.limiter.reset()
        print("phase 2: burst of 15 requests from one key against a 10/minute limit")
        burst = asyncio.run(fire(base_url, api_key, bodies_for(cases[:1], 15), 15))
        burst_ok = (
            burst["status_codes"].get(429) == 5
            and burst["status_codes"].get(200, 0) + burst["status_codes"].get(202, 0) == 10
        )
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    return {
        "mode": "local",
        "db_pool_max_size": settings.db_pool_max_size,
        "model_latency_s": args.model_latency,
        "concurrency": args.concurrency,
        "load": load,
        "rate_limit_burst": {**burst, "passed": burst_ok},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", help="deployed service; omit for the local in-process run")
    ap.add_argument("--api-key", help="service API key (remote mode)")
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument(
        "--model-latency", type=float, default=1.0, help="seconds per model call (local)"
    )
    ap.add_argument("--port", type=int, default=8799)
    args = ap.parse_args()

    if args.url:
        if not args.api_key:
            raise SystemExit("--api-key is required with --url")
        cases = [c for c in load_cases() if not c.expected["clarify"]]
        report: dict[str, Any] = {
            "mode": "remote",
            "url": args.url,
            "load": asyncio.run(
                fire(args.url, args.api_key, bodies_for(cases, args.requests), args.concurrency)
            ),
        }
    else:
        report = run_local(args)

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    load = report["load"]
    ok = set(load["status_codes"]) <= {200, 202} and report.get("rate_limit_burst", {}).get(
        "passed", True
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
