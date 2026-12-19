"""Structured LLM calls with retries and a cross-provider fallback chain.

For each provider in the chain (Gemini -> Groq -> OpenRouter -> local Ollama by default):

- Transient errors (429, 5xx, timeouts, connection errors) are retried with exponential backoff
  and jitter, up to `llm_retries` attempts.
- Output that does not validate against the schema is re-asked once with the validation error
  attached ("repair"); if it is still invalid, the next provider is tried.
- Permanent errors (bad key, unknown model, 4xx) skip straight to the next provider.

Every call is recorded as an `LLMCall` so runs carry an audit trail of which model answered.
"""

import json
import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

from app.settings import Settings

logger = logging.getLogger(__name__)

TRANSIENT_NAMES = ("RateLimit", "Timeout", "Connection", "InternalServer", "ServiceUnavailable")


class LLMError(Exception):
    pass


class LLMUnavailableError(LLMError):
    """Every provider in the chain failed."""

    def __init__(self, purpose: str, errors: list[str]) -> None:
        super().__init__(f"No model could complete {purpose!r}: " + " | ".join(errors))
        self.errors = errors


class _InvalidOutputError(LLMError):
    pass


@dataclass
class LLMCall:
    purpose: str
    provider: str
    model: str
    ok: bool
    attempts: int
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    repaired: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMResult[T: BaseModel]:
    value: T
    call: LLMCall
    failed_calls: list[LLMCall] = field(default_factory=list)

    @property
    def calls(self) -> list[LLMCall]:
        return [*self.failed_calls, self.call]


class LLMClient(Protocol):
    def structured[T: BaseModel](
        self,
        schema: type[T],
        system: str,
        user: str,
        *,
        purpose: str,
        avoid_provider: str | None = None,
    ) -> LLMResult[T]: ...


QUOTA_REST_S = 900  # skip a model whose daily quota ran out, then try it again
_SCHEMA_KEYS = {"properties", "description", "title", "type", "required", "additionalProperties"}


def unwrap_schema_echo(raw: Any) -> dict[str, Any] | None:
    """Some models (seen with gpt-oss on Groq) answer in the schema's own shape:
    {"description": "", "properties": {...the real answer...}}. Return the inner answer."""
    content = raw.content if isinstance(raw, AIMessage) else None
    if not isinstance(content, str):
        return None
    try:
        data = json.loads(content)
    except ValueError:
        return None
    if (
        isinstance(data, dict)
        and isinstance(data.get("properties"), dict)
        and set(data) <= _SCHEMA_KEYS
    ):
        inner: dict[str, Any] = data["properties"]
        return inner
    return None


def is_quota_exhausted(exc: BaseException) -> bool:
    """A daily (not per-minute) quota is used up: retrying soon cannot succeed."""
    text = str(exc)[:4000].lower()
    return "perday" in text or "per day" in text or "daily limit" in text


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    if is_quota_exhausted(exc):
        return False
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value == 429 or value >= 500
    response_status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(response_status, int):
        return response_status == 429 or response_status >= 500
    name = type(exc).__name__
    return any(part in name for part in TRANSIENT_NAMES) or "429" in str(exc)[:200]


ModelFactory = Callable[[Settings], list[tuple[str, BaseChatModel]]]


def _gemini(s: Settings) -> list[tuple[str, BaseChatModel]]:
    from langchain_google_genai import ChatGoogleGenerativeAI

    assert s.gemini_api_key is not None
    return [
        (
            s.gemini_model,
            ChatGoogleGenerativeAI(
                model=s.gemini_model,
                api_key=s.gemini_api_key,
                temperature=0,
                timeout=s.llm_timeout_s,
                max_retries=0,
            ),
        )
    ]


def _groq(s: Settings) -> list[tuple[str, BaseChatModel]]:
    from langchain_groq import ChatGroq

    assert s.groq_api_key is not None
    return [
        (
            s.groq_model,
            ChatGroq(
                model_name=s.groq_model,
                api_key=s.groq_api_key,
                temperature=0,
                timeout=s.llm_timeout_s,
                max_retries=0,
            ),
        )
    ]


def _openrouter(s: Settings) -> list[tuple[str, BaseChatModel]]:
    from langchain_openai import ChatOpenAI

    assert s.openrouter_api_key is not None
    return [
        (
            model,
            ChatOpenAI(
                model=model,
                api_key=s.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
                temperature=0,
                timeout=s.llm_timeout_s,
                max_retries=0,
            ),
        )
        for model in s.openrouter_models
    ]


def _ollama(s: Settings) -> list[tuple[str, BaseChatModel]]:
    from langchain_ollama import ChatOllama

    return [
        (
            s.ollama_model,
            ChatOllama(
                model=s.ollama_model,
                base_url=s.ollama_base_url,
                temperature=0,
                client_kwargs={"timeout": s.llm_timeout_s * 3},
            ),
        )
    ]


FACTORIES: dict[str, ModelFactory] = {
    "gemini": _gemini,
    "groq": _groq,
    "openrouter": _openrouter,
    "ollama": _ollama,
}


class ChainLLM:
    def __init__(
        self,
        settings: Settings,
        factories: dict[str, ModelFactory] | None = None,
        *,
        backoff_s: float = 1.0,
    ) -> None:
        self.settings = settings
        self.factories = factories or FACTORIES
        self.backoff_s = backoff_s
        self.callbacks: list[Any] = []  # extra callbacks; tracing comes from the graph config
        self._models: dict[str, list[tuple[str, BaseChatModel]]] = {}
        self._resting: dict[str, float] = {}  # model -> monotonic time its daily quota may be back

    def providers(self) -> list[str]:
        if self.factories is FACTORIES:
            return self.settings.configured_models
        return [p for p in self.settings.llm_chain if p in self.factories]

    def _models_for(self, provider: str) -> list[tuple[str, BaseChatModel]]:
        if provider not in self._models:
            self._models[provider] = self.factories[provider](self.settings)
        return self._models[provider]

    def structured[T: BaseModel](
        self,
        schema: type[T],
        system: str,
        user: str,
        *,
        purpose: str,
        avoid_provider: str | None = None,
    ) -> LLMResult[T]:
        providers = self.providers()
        if avoid_provider in providers and len(providers) > 1:
            # e.g. the judge should not be the model that wrote the draft.
            providers = [p for p in providers if p != avoid_provider] + [avoid_provider]
        if not providers:
            raise LLMUnavailableError(purpose, ["no model provider is configured"])

        failed: list[LLMCall] = []
        for provider in providers:
            try:
                models = self._models_for(provider)
            except Exception as exc:  # misconfiguration: skip the provider
                failed.append(LLMCall(purpose, provider, "?", False, 0, 0, error=repr(exc)[:200]))
                continue
            for model_name, chat in models:
                if self._resting.get(f"{provider}/{model_name}", 0.0) > time.monotonic():
                    failed.append(
                        LLMCall(
                            purpose, provider, model_name, False, 0, 0, error="daily quota used up"
                        )
                    )
                    continue
                call = self._try_model(provider, model_name, chat, schema, system, user, purpose)
                if isinstance(call, LLMResult):
                    call.failed_calls = failed
                    return call
                failed.append(call)
        raise LLMUnavailableError(purpose, [f"{c.provider}/{c.model}: {c.error}" for c in failed])

    def _try_model[T: BaseModel](
        self,
        provider: str,
        model_name: str,
        chat: BaseChatModel,
        schema: type[T],
        system: str,
        user: str,
        purpose: str,
    ) -> LLMResult[T] | LLMCall:
        started = time.perf_counter()
        runnable = chat.with_structured_output(schema, method="json_schema", include_raw=True)
        messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(user)]
        attempts, tokens_in, tokens_out, repaired = 0, 0, 0, False
        # No "callbacks" key unless set: an explicit list would hide the tracing callbacks the
        # graph passes down through the run context.
        config: RunnableConfig = {
            "run_name": purpose,
            "metadata": {"purpose": purpose, "provider": provider},
        }
        if self.callbacks:
            config["callbacks"] = self.callbacks

        def failure(error: str) -> LLMCall:
            elapsed = round((time.perf_counter() - started) * 1000, 1)
            logger.warning(
                "llm call failed",
                extra={
                    "purpose": purpose,
                    "provider": provider,
                    "model": model_name,
                    "error": error,
                },
            )
            return LLMCall(
                purpose,
                provider,
                model_name,
                False,
                attempts,
                elapsed,
                tokens_in,
                tokens_out,
                repaired,
                error[:300],
            )

        while attempts < self.settings.llm_retries:
            attempts += 1
            try:
                out = runnable.invoke(messages, config=config)
            except Exception as exc:
                if is_quota_exhausted(exc):
                    self._resting[f"{provider}/{model_name}"] = time.monotonic() + QUOTA_REST_S
                if is_transient(exc) and attempts < self.settings.llm_retries:
                    delay = self.backoff_s * 2 ** (attempts - 1) * (0.5 + random.random())  # noqa: S311
                    time.sleep(min(delay, 20))
                    continue
                return failure(f"{type(exc).__name__}: {str(exc)[:200]}")
            raw = out.get("raw") if isinstance(out, dict) else None
            if isinstance(raw, AIMessage) and raw.usage_metadata:
                tokens_in += raw.usage_metadata.get("input_tokens", 0)
                tokens_out += raw.usage_metadata.get("output_tokens", 0)
            parsed = out.get("parsed") if isinstance(out, dict) else out
            error = out.get("parsing_error") if isinstance(out, dict) else None
            try:
                value = schema.model_validate(parsed) if parsed is not None else None
            except ValidationError as exc:
                value, error = None, exc
            if value is None and (inner := unwrap_schema_echo(raw)) is not None:
                try:
                    value = schema.model_validate(inner)
                except ValidationError as exc:
                    error = exc
            if value is not None:
                call = LLMCall(
                    purpose,
                    provider,
                    model_name,
                    True,
                    attempts,
                    round((time.perf_counter() - started) * 1000, 1),
                    tokens_in,
                    tokens_out,
                    repaired,
                )
                return LLMResult(value=value, call=call)
            if repaired:
                return failure(f"invalid output after repair: {str(error)[:200]}")
            # Re-ask once with the validation error attached.
            repaired = True
            messages = [
                *messages,
                HumanMessage(
                    "Your previous answer did not match the required JSON schema. "
                    f"Validation error: {str(error)[:800]}. Answer again with valid JSON only."
                ),
            ]
            attempts -= 1  # a repair is not a transport retry
        return failure("retries exhausted")


def total_tokens(calls: Sequence[LLMCall]) -> int:
    return sum(c.input_tokens + c.output_tokens for c in calls)
