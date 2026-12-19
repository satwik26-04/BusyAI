"""Test doubles for the agent: a scripted LLM and a search over the real knowledge base text."""

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.llm.client import LLMCall, LLMResult, LLMUnavailableError
from app.rag.chunking import load_corpus
from app.rag.retrieval import RetrievedChunk

KB_DIR = Path(__file__).parents[1] / "data" / "kb"
CORPUS = {c.id: c for c in load_corpus(KB_DIR)}

Response = BaseModel | Exception | Callable[[str], BaseModel]


class ScriptedLLM:
    """Returns queued responses per purpose ("parse", "plan", "draft", "judge", ...)."""

    def __init__(self, script: dict[str, list[Response]] | None = None) -> None:
        self.script: dict[str, list[Response]] = defaultdict(list, script or {})
        self.calls: list[dict[str, Any]] = []

    def add(self, purpose: str, *responses: Response) -> None:
        self.script[purpose].extend(responses)

    def providers(self) -> list[str]:
        return ["fake"]

    def structured[T: BaseModel](
        self,
        schema: type[T],
        system: str,
        user: str,
        *,
        purpose: str,
        avoid_provider: str | None = None,
    ) -> LLMResult[T]:
        self.calls.append({"purpose": purpose, "user": user, "avoid_provider": avoid_provider})
        key = purpose if self.script.get(purpose) else purpose.split("_")[0]
        queue = self.script.get(key) or []
        if not queue:
            raise AssertionError(f"no scripted response left for {purpose!r}")
        item = queue.pop(0) if len(queue) > 1 else queue[0]  # last response repeats
        if isinstance(item, Exception):
            raise item
        value = item(user) if callable(item) and not isinstance(item, BaseModel) else item
        assert isinstance(value, schema), f"{purpose}: expected {schema.__name__}"
        call = LLMCall(purpose, "fake", "scripted", True, 1, 1.0, 100, 50)
        return LLMResult(value=value, call=call)


def unavailable(purpose: str) -> LLMUnavailableError:
    return LLMUnavailableError(purpose, ["fake: down"])


class FakeSearch:
    """Returns the given knowledge-base chunks for every query, with a fixed similarity."""

    def __init__(self, ids: list[str], similarity: float = 0.8) -> None:
        missing = [i for i in ids if i not in CORPUS]
        assert not missing, f"unknown chunk ids {missing}"
        self.ids = ids
        self.similarity = similarity
        self.queries: list[str] = []
        self.extra: dict[str, str] = {}

    def __call__(self, query: str, k: int) -> list[RetrievedChunk]:
        self.queries.append(query)
        out = []
        for rank, cid in enumerate(self.ids[:k]):
            c = CORPUS[cid]
            out.append(
                RetrievedChunk(
                    id=c.id,
                    source=c.source,
                    title=c.title,
                    section=c.section,
                    content=self.extra.get(cid, c.content),
                    similarity=self.similarity,
                    score=1 / (61 + rank),
                    vector_rank=rank + 1,
                    text_rank=None,
                )
            )
        return out
