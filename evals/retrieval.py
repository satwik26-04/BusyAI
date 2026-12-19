"""Retrieval eval: Recall@5 and MRR of hybrid search against expected source chunks.

Run with `uv run python -m evals.retrieval` (uses TEST_DATABASE_URL, ingests the KB first).
Exits non-zero when a metric is below its threshold in evals/thresholds.json.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from app.db import pool
from app.db.migrate import upgrade_to_head
from app.rag.embeddings import Embedder, get_embedder
from app.rag.ingest import ingest
from app.rag.retrieval import hybrid_search
from app.settings import Settings

EVALS_DIR = Path(__file__).parent
REPORTS_DIR = EVALS_DIR / "reports"


@dataclass(frozen=True)
class Case:
    query: str
    expected: list[str]


@dataclass(frozen=True)
class CaseResult:
    query: str
    expected: list[str]
    retrieved: list[str]
    recall: float
    reciprocal_rank: float


def load_cases(path: Path = EVALS_DIR / "retrieval.jsonl") -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case(**json.loads(line)) for line in lines if line.strip()]


def score(case: Case, retrieved: list[str], k: int = 5) -> CaseResult:
    top = retrieved[:k]
    hits = [cid for cid in case.expected if cid in top]
    rr = next((1 / (i + 1) for i, cid in enumerate(top) if cid in case.expected), 0.0)
    return CaseResult(case.query, case.expected, top, len(hits) / len(case.expected), rr)


def evaluate(settings: Settings, embedder: Embedder, cases: list[Case]) -> dict[str, object]:
    def search(query: str) -> list[str]:
        hits = pool.run(
            lambda conn: hybrid_search(
                conn, embedder, query, k=5, candidates=settings.retrieval_candidates
            )
        )
        return [h.id for h in hits]

    results = [score(case, search(case.query)) for case in cases]
    n = len(results)
    return {
        "cases": n,
        "recall_at_5": round(sum(r.recall for r in results) / n, 4),
        "mrr": round(sum(r.reciprocal_rank for r in results) / n, 4),
        "misses": [r.__dict__ for r in results if r.recall < 1],
    }


def main() -> int:
    base = Settings()
    if base.test_database_url is None:
        print("TEST_DATABASE_URL is not set", file=sys.stderr)
        return 2
    settings = base.model_copy(update={"database_url": base.test_database_url})
    upgrade_to_head(base.test_database_url.get_secret_value())
    pool.open_pool(settings)
    try:
        embedder = get_embedder(settings)
        pool.run(lambda conn: ingest(conn, settings, embedder))
        report = evaluate(settings, embedder, load_cases())
    finally:
        pool.close_pool()

    thresholds = json.loads((EVALS_DIR / "thresholds.json").read_text())["retrieval"]
    failed = {m: report[m] for m, t in thresholds.items() if float(report[m]) < t}  # type: ignore[arg-type]
    report["thresholds"] = thresholds
    report["passed"] = not failed
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "retrieval.json").write_text(json.dumps(report, indent=2))

    print(f"Recall@5 {report['recall_at_5']:.3f} (target {thresholds['recall_at_5']})")
    print(f"MRR      {report['mrr']:.3f} (target {thresholds['mrr']})")
    for miss in report["misses"]:  # type: ignore[attr-defined]
        print(f"  miss: {miss['query']!r} expected {miss['expected']} got {miss['retrieved']}")
    if failed:
        print(f"FAILED: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
