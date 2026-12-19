"""Mirror the golden set into a Langfuse dataset and record an eval run against it.

    uv run python -m evals.langfuse_sync          # upload or update the dataset items only

`python -m evals.agent --langfuse` calls `push_run` after scoring, so each eval run appears in
Langfuse as a dataset run with per-item scores and the aggregate metrics as run-level scores.
"""

import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from app import __version__
from app.settings import Settings

if TYPE_CHECKING:
    from langfuse import Langfuse

    from evals.agent import Case, CaseResult

DATASET = "busyai-golden"


def client(settings: Settings) -> "Langfuse":
    from langfuse import Langfuse

    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        raise SystemExit("LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are not set")
    return Langfuse(
        public_key=settings.langfuse_public_key.get_secret_value(),
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_host,
        environment="evals",
        release=__version__,
    )


def item_id(case_id: str) -> str:
    return f"{DATASET}-{case_id}"


def sync_dataset(lf: "Langfuse", cases: "list[Case]") -> None:
    lf.create_dataset(
        name=DATASET,
        description="Golden purchase requests for the BusyAI agent (evals/golden.jsonl).",
        metadata={"source": "evals/golden.jsonl"},
    )
    for case in cases:
        lf.create_dataset_item(
            dataset_name=DATASET,
            id=item_id(case.id),
            input={"text": case.text, "hints": case.hints, "create_po": case.create_po},
            expected_output=case.expected,
            metadata={"case_id": case.id, "tags": case.tags},
        )


def push_run(
    settings: Settings,
    llm: str,
    cases: "list[Case]",
    results: "list[CaseResult]",
    metrics: dict[str, Any],
) -> None:
    from langfuse import Evaluation

    lf = client(settings)
    sync_dataset(lf, cases)
    by_item = {item_id(r.id): r for r in results}
    dataset = lf.get_dataset(DATASET)
    items = [i for i in dataset.items if i.id in by_item]

    def task(*, item: Any, **_: Any) -> dict[str, Any]:
        r = by_item[item.id]
        return {
            "status": r.status,
            "recommendation": r.details.get("recommendation"),
            "route": r.details.get("route"),
            "asked_for": r.details.get("asked_for"),
            "scores": r.scores,
            "latency_s": r.latency_s,
            "tokens": r.tokens,
        }

    def per_item(*, output: dict[str, Any], **_: Any) -> list[Evaluation]:
        return [
            Evaluation(name=k, value=float(v)) for k, v in output["scores"].items() if v is not None
        ]

    def per_run(**_: Any) -> list[Evaluation]:
        return [
            Evaluation(name=f"run_{k}", value=float(v))
            for k, v in metrics.items()
            if isinstance(v, int | float)
        ]

    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    lf.run_experiment(
        name=f"agent-{llm}",
        run_name=f"agent-{llm} {stamp}",
        data=items,
        task=task,
        evaluators=[per_item],
        run_evaluators=[per_run],
        max_concurrency=4,
        metadata={"llm": llm, "version": __version__, "cases": str(len(results))},
    )
    lf.flush()
    print(f"Langfuse: recorded run 'agent-{llm} {stamp}' on dataset {DATASET}")


def main() -> int:
    from evals.agent import load_cases

    lf = client(Settings())
    cases = load_cases()
    sync_dataset(lf, cases)
    lf.flush()
    print(f"Langfuse: {len(cases)} items in dataset {DATASET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
