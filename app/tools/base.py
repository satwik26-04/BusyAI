"""Tool framework: typed specs plus a runner that adds timeouts, retries and a circuit breaker.

Every tool call returns a `ToolOutcome`, never an exception, so the agent can be told a tool failed
and decide to continue or escalate. Side-effect tools (`requires_approval=True`) are refused unless
the call carries a human approval, which keeps the rule enforced even if the graph has a bug.
"""

import logging
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from app.settings import Settings

logger = logging.getLogger(__name__)


class ToolError(Exception):
    """A tool failed. `retryable` marks transient failures (network, timeouts, 5xx)."""

    error_type = "tool_error"

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class ToolNotFoundError(ToolError):
    error_type = "not_found"


class ToolTimeoutError(ToolError):
    error_type = "timeout"


class CircuitOpenError(ToolError):
    error_type = "circuit_open"


@dataclass(frozen=True)
class Approval:
    approved_by: str
    approval_id: str


@dataclass
class ToolContext:
    settings: Settings
    run_id: str = "adhoc"
    approval: Approval | None = None


@dataclass(frozen=True)
class ToolSpec[I: BaseModel, O: BaseModel]:
    name: str
    description: str
    input_model: type[I]
    output_model: type[O]
    fn: Callable[[I, ToolContext], O]
    read_only: bool = True
    requires_approval: bool = False
    timeout_s: float = 10.0

    def schema(self) -> dict[str, Any]:
        """JSON description handed to the model in the planning prompt."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.input_model.model_json_schema(),
            "requires_human_approval": self.requires_approval,
        }


class ToolOutcome(BaseModel):
    tool: str
    ok: bool
    args: dict[str, Any]
    output: dict[str, Any] | None = None
    error: str | None = None
    error_type: str | None = None
    attempts: int = 0
    duration_ms: float = 0.0


@dataclass
class CircuitBreaker:
    """Opens after `threshold` consecutive failures; half-opens after `reset_after_s`."""

    threshold: int = 5
    reset_after_s: float = 30.0
    failures: int = 0
    opened_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def state(self) -> Literal["closed", "open", "half_open"]:
        with self._lock:
            if self.opened_at is None:
                return "closed"
            if time.monotonic() - self.opened_at >= self.reset_after_s:
                return "half_open"
            return "open"

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = time.monotonic()


class ToolRunner:
    def __init__(
        self,
        tools: list[ToolSpec[Any, Any]],
        *,
        read_only_retries: int = 2,
        breaker_threshold: int = 5,
        breaker_reset_s: float = 30.0,
        backoff_s: float = 0.3,
    ) -> None:
        self.tools = {t.name: t for t in tools}
        self.read_only_retries = read_only_retries
        self.backoff_s = backoff_s
        self.breakers = {t.name: CircuitBreaker(breaker_threshold, breaker_reset_s) for t in tools}
        # Threads let us enforce a timeout on blocking code. A timed-out call keeps running in its
        # thread until it returns, which is why side-effect tools rely on idempotency keys.
        self._executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tool")

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]

    def call(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        started = time.perf_counter()

        def outcome(**kw: Any) -> ToolOutcome:
            result = ToolOutcome(
                tool=name,
                args=args,
                duration_ms=round((time.perf_counter() - started) * 1000, 1),
                **kw,
            )
            logger.info(
                "tool call",
                extra={
                    "tool": name,
                    "ok": result.ok,
                    "error_type": result.error_type,
                    "attempts": result.attempts,
                    "duration_ms": result.duration_ms,
                    "run_id": ctx.run_id,
                },
            )
            return result

        spec = self.tools.get(name)
        if spec is None:
            return outcome(ok=False, error=f"Unknown tool {name!r}", error_type="unknown_tool")
        if spec.requires_approval and ctx.approval is None:
            return outcome(
                ok=False,
                error=f"{name} has side effects and needs a human approval first",
                error_type="approval_required",
            )
        try:
            parsed = spec.input_model.model_validate(args)
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return outcome(ok=False, error=errors, error_type="invalid_arguments")

        breaker = self.breakers[name]
        if breaker.state() == "open":
            return outcome(
                ok=False,
                error=f"{name} is temporarily unavailable after repeated failures",
                error_type=CircuitOpenError.error_type,
            )

        max_attempts = 1 + (self.read_only_retries if spec.read_only else 0)
        attempt = 0
        while True:
            attempt += 1
            try:
                future = self._executor.submit(spec.fn, parsed, ctx)
                try:
                    result = future.result(timeout=spec.timeout_s)
                except FutureTimeout as exc:
                    raise ToolTimeoutError(
                        f"{name} timed out after {spec.timeout_s:g}s", retryable=True
                    ) from exc
                validated = spec.output_model.model_validate(result)
            except ToolError as exc:
                if exc.retryable:
                    breaker.record_failure()
                if exc.retryable and attempt < max_attempts and breaker.state() != "open":
                    time.sleep(self.backoff_s * 2 ** (attempt - 1) * (0.5 + random.random()))  # noqa: S311
                    continue
                return outcome(
                    ok=False, error=str(exc), error_type=exc.error_type, attempts=attempt
                )
            except Exception as exc:
                breaker.record_failure()
                logger.exception("tool crashed", extra={"tool": name})
                return outcome(
                    ok=False,
                    error=f"{name} failed unexpectedly ({type(exc).__name__})",
                    error_type="internal_error",
                    attempts=attempt,
                )
            breaker.record_success()
            return outcome(ok=True, output=validated.model_dump(mode="json"), attempts=attempt)
