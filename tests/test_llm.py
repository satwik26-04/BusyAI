from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from app.llm.client import (
    ChainLLM,
    LLMUnavailableError,
    is_quota_exhausted,
    is_transient,
    unwrap_schema_echo,
)
from app.settings import Settings


class Answer(BaseModel):
    value: int


class HTTPError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class StubModel:
    """Mimics a chat model's with_structured_output(...).invoke(...) contract."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls = 0
        self.messages: list[Any] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "StubModel":
        assert kwargs["include_raw"] is True
        return self

    def invoke(self, messages: Any, config: Any = None) -> Any:
        self.calls += 1
        self.messages.append(messages)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        raw = AIMessage(
            "", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        )
        if isinstance(outcome, dict):
            return {"raw": raw, "parsed": None, "parsing_error": ValueError("bad json")}
        return {"raw": raw, "parsed": outcome, "parsing_error": None}


def chain(settings: Settings, models: dict[str, StubModel]) -> ChainLLM:
    settings.llm_chain = list(models)
    factories = {name: (lambda s, m=m, n=name: [(f"{n}-model", m)]) for name, m in models.items()}
    return ChainLLM(settings, factories, backoff_s=0)  # type: ignore[arg-type]


def test_first_provider_answers(settings: Settings) -> None:
    a = StubModel([Answer(value=1)])
    result = chain(settings, {"a": a, "b": StubModel([Answer(value=2)])}).structured(
        Answer, "sys", "user", purpose="t"
    )
    assert result.value.value == 1
    assert result.call.provider == "a"
    assert result.call.input_tokens == 10


def test_transient_errors_are_retried(settings: Settings) -> None:
    a = StubModel([HTTPError(429), HTTPError(503), Answer(value=7)])
    result = chain(settings, {"a": a}).structured(Answer, "s", "u", purpose="t")
    assert result.value.value == 7 and result.call.attempts == 3


def test_falls_back_after_retries_are_exhausted(settings: Settings) -> None:
    a = StubModel([HTTPError(429)])
    b = StubModel([Answer(value=2)])
    result = chain(settings, {"a": a, "b": b}).structured(Answer, "s", "u", purpose="t")
    assert result.call.provider == "b"
    assert a.calls == settings.llm_retries
    assert [c.provider for c in result.calls] == ["a", "b"]


def test_permanent_error_skips_provider_without_retry(settings: Settings) -> None:
    a = StubModel([HTTPError(401)])
    b = StubModel([Answer(value=2)])
    chain(settings, {"a": a, "b": b}).structured(Answer, "s", "u", purpose="t")
    assert a.calls == 1


def test_invalid_output_is_repaired_once_with_the_error(settings: Settings) -> None:
    a = StubModel([{"invalid": True}, Answer(value=3)])
    result = chain(settings, {"a": a}).structured(Answer, "s", "u", purpose="t")
    assert result.value.value == 3 and result.call.repaired
    assert "did not match the required JSON schema" in a.messages[1][-1].content


def test_schema_shaped_answer_is_unwrapped_without_a_repair(settings: Settings) -> None:
    class EchoModel(StubModel):
        def invoke(self, messages: Any, config: Any = None) -> Any:
            self.calls += 1
            raw = AIMessage('{"description": "", "properties": {"value": 5}}')
            return {"raw": raw, "parsed": None, "parsing_error": ValueError("bad shape")}

    a = EchoModel([])
    result = chain(settings, {"a": a}).structured(Answer, "s", "u", purpose="t")
    assert result.value.value == 5 and not result.call.repaired and a.calls == 1


def test_unwrap_leaves_real_answers_alone() -> None:
    assert unwrap_schema_echo(AIMessage('{"properties": {"a": 1}, "value": 2}')) is None
    assert unwrap_schema_echo(AIMessage("not json")) is None
    assert unwrap_schema_echo(None) is None


def test_invalid_twice_moves_to_next_provider(settings: Settings) -> None:
    a = StubModel([{"invalid": True}])
    b = StubModel([Answer(value=4)])
    result = chain(settings, {"a": a, "b": b}).structured(Answer, "s", "u", purpose="t")
    assert result.call.provider == "b" and a.calls == 2


def test_all_down_raises_with_every_error(settings: Settings) -> None:
    with pytest.raises(LLMUnavailableError) as info:
        chain(
            settings, {"a": StubModel([HTTPError(500)]), "b": StubModel([HTTPError(400)])}
        ).structured(Answer, "s", "u", purpose="draft")
    assert len(info.value.errors) == 2


def test_avoid_provider_moves_it_last(settings: Settings) -> None:
    a, b = StubModel([Answer(value=1)]), StubModel([Answer(value=2)])
    result = chain(settings, {"a": a, "b": b}).structured(
        Answer, "s", "u", purpose="judge", avoid_provider="a"
    )
    assert result.call.provider == "b" and a.calls == 0


def test_configured_models_follow_chain_and_keys(settings: Settings) -> None:
    from pydantic import SecretStr

    settings.groq_api_key = SecretStr("g")
    settings.gemini_api_key = SecretStr("x")
    settings.llm_chain = ["groq", "gemini", "ollama"]
    assert settings.configured_models == ["groq", "gemini"]
    settings.ollama_base_url = "http://localhost:11434"
    assert settings.configured_models == ["groq", "gemini", "ollama"]


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (HTTPError(429), True),
        (HTTPError(502), True),
        (HTTPError(400), False),
        (TimeoutError(), True),
    ],
)
def test_is_transient(exc: Exception, expected: bool) -> None:
    assert is_transient(exc) is expected


def test_daily_quota_is_not_retried_and_the_model_rests(settings: Settings) -> None:
    daily = HTTPError(429)
    daily.args = (
        "429 quota exceeded, quota_id: GenerateRequestsPerDayPerProjectPerModel-FreeTier",
    )
    assert is_quota_exhausted(daily) and not is_transient(daily)
    a, b = StubModel([daily]), StubModel([Answer(value=2)])
    llm = chain(settings, {"a": a, "b": b})
    assert llm.structured(Answer, "s", "u", purpose="t").call.provider == "b"
    assert a.calls == 1
    llm.structured(Answer, "s", "u", purpose="t")
    assert a.calls == 1  # skipped while resting
