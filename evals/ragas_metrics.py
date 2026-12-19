"""Ragas metrics for the agent's drafts. Needs the optional group: `uv sync --group evals`.

- faithfulness: share of the draft's statements that the retrieved sources support
- answer_relevancy: how well the draft answers the request (LLM + embeddings)
- context_precision: LLM-judged usefulness of the retrieved chunks, rank-weighted
- id_context_precision: share of retrieved chunk ids that are expected sources (no LLM)

The judge model is the first configured provider; embeddings are the service's own fastembed.
"""

from typing import TYPE_CHECKING, Any

from app.rag.embeddings import Embedder
from app.settings import Settings

if TYPE_CHECKING:
    from evals.agent import Case


def _lc_embeddings(embedder: Embedder) -> Any:
    from langchain_core.embeddings import Embeddings

    class FastEmbedLC(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embedder.embed_passages(texts)

        def embed_query(self, text: str) -> list[float]:
            return embedder.embed_query(text)

    return FastEmbedLC()


def _response(draft: dict[str, Any]) -> str:
    claims = " ".join(r.get("claim", "") for r in draft.get("reasons", []))
    return f"Recommendation: {draft.get('recommendation')}. {draft.get('summary', '')} {claims}"


def ragas_scores(
    settings: Settings,
    embedder: Embedder,
    cases: "list[Case]",
    states: dict[str, dict[str, Any]],
) -> dict[str, float | None]:
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        IDBasedContextPrecision,
        LLMContextPrecisionWithoutReference,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    from app.llm.client import FACTORIES

    providers = settings.configured_models
    if not providers:
        print("Ragas skipped: no model provider configured for the judge")
        return {}
    _, chat = FACTORIES[providers[0]](settings)[0]

    rows = []
    for case in cases:
        state = states.get(case.id) or {}
        draft = state.get("draft")
        retrieved = state.get("retrieved") or []
        if not draft or not retrieved:
            continue  # clarifications and failed runs have no draft to judge
        rows.append(
            {
                "user_input": case.text,
                "response": _response(draft),
                "retrieved_contexts": [c["content"] for c in retrieved],
                "retrieved_context_ids": [c["id"] for c in retrieved],
                "reference_context_ids": case.expected["sources"] or ["none"],
            }
        )
    if not rows:
        return {}

    result = evaluate(
        dataset=EvaluationDataset.from_list(rows),
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithoutReference(),
            IDBasedContextPrecision(),
        ],
        llm=LangchainLLMWrapper(chat),
        embeddings=LangchainEmbeddingsWrapper(_lc_embeddings(embedder)),
        run_config=RunConfig(max_workers=2, timeout=120, max_retries=3),
        show_progress=False,
    )
    from ragas.dataset_schema import EvaluationResult

    assert isinstance(result, EvaluationResult)
    frame = result.to_pandas()
    names = {
        "faithfulness": "ragas_faithfulness",
        "answer_relevancy": "ragas_answer_relevancy",
        "llm_context_precision_without_reference": "ragas_context_precision",
        "id_based_context_precision": "ragas_id_context_precision",
    }
    out: dict[str, float | None] = {}
    for col, name in names.items():
        if col in frame:
            values = frame[col].dropna()
            out[name] = round(float(values.mean()), 4) if len(values) else None
    return out
