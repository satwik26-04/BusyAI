"""Run lifecycle: start, pause, resume, fail. Persists every run so it survives restarts.

The LangGraph checkpointer holds the graph state after every node; the `runs` table holds what the
API serves (status, pending question, result, error). A paused run can wait for hours and resume
after a restart because both live in Postgres.
"""

import logging
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol

from langgraph.types import Command
from psycopg.types.json import Jsonb

from app.db import pool
from app.graph.state import RunStatus
from app.llm.client import LLMUnavailableError
from app.log import request_id_var
from app.observability import Tracer, trace_id_for

logger = logging.getLogger(__name__)

RECURSION_LIMIT = 40


class RunNotFoundError(LookupError):
    pass


class RunNotPendingError(RuntimeError):
    pass


@dataclass
class RunRecord:
    run_id: str
    status: RunStatus
    requester: str
    api_key_label: str
    request_text: str
    create_po: bool
    pending: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class RunStore(Protocol):
    def create(self, rec: RunRecord) -> None: ...
    def get(self, run_id: str) -> RunRecord | None: ...
    def claim_pending(self, run_id: str) -> bool: ...
    def save(
        self,
        run_id: str,
        status: RunStatus,
        *,
        pending: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> None: ...
    def dead_letter(self, run_id: str, stage: str, exc: BaseException) -> None: ...
    def stale_running(self, older_than_s: int) -> list[str]: ...
    def list_runs(
        self, status: RunStatus | None, limit: int, exclude_label: str | None = None
    ) -> list[RunRecord]: ...
    def audit(self, entry: "AuditEntry") -> None: ...
    def audit_trail(self, run_id: str) -> list["AuditEntry"]: ...


@dataclass
class AuditEntry:
    run_id: str
    actor: str
    action: str
    kind: str | None = None
    comment: str | None = None
    changes: list[str] | None = None
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class PgRunStore:
    COLUMNS = (
        "run_id, status, requester, api_key_label, request_text, create_po, pending, result, "
        "error, created_at, updated_at"
    )

    def create(self, rec: RunRecord) -> None:
        pool.run(
            lambda conn: conn.execute(
                "INSERT INTO runs (run_id, status, requester, api_key_label, request_text, create_po) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    rec.run_id,
                    rec.status,
                    rec.requester,
                    rec.api_key_label,
                    rec.request_text,
                    rec.create_po,
                ),
            )
        )

    def get(self, run_id: str) -> RunRecord | None:
        row = pool.run(
            lambda conn: conn.execute(
                f"SELECT {self.COLUMNS} FROM runs WHERE run_id = %s",  # noqa: S608 - fixed column list
                (run_id,),
            ).fetchone()
        )
        return RunRecord(**row) if row else None

    def claim_pending(self, run_id: str) -> bool:
        """Atomically move pending_approval -> running, so a run is resumed at most once."""
        row = pool.run(
            lambda conn: conn.execute(
                "UPDATE runs SET status = 'running', updated_at = now() "
                "WHERE run_id = %s AND status = 'pending_approval' RETURNING run_id",
                (run_id,),
            ).fetchone()
        )
        return row is not None

    def save(
        self,
        run_id: str,
        status: RunStatus,
        *,
        pending: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> None:
        pool.run(
            lambda conn: conn.execute(
                "UPDATE runs SET status = %s, pending = %s, result = %s, error = %s, "
                "updated_at = now() WHERE run_id = %s",
                (
                    status,
                    Jsonb(pending) if pending is not None else None,
                    Jsonb(result) if result is not None else None,
                    Jsonb(error) if error is not None else None,
                    run_id,
                ),
            )
        )

    def dead_letter(self, run_id: str, stage: str, exc: BaseException) -> None:
        pool.run(
            lambda conn: conn.execute(
                "INSERT INTO dead_letters (run_id, stage, error_type, message, details) "
                "VALUES (%s, %s, %s, %s, %s)",
                (
                    run_id,
                    stage,
                    type(exc).__name__,
                    str(exc)[:2000],
                    Jsonb({"repr": repr(exc)[:2000]}),
                ),
            )
        )

    def stale_running(self, older_than_s: int) -> list[str]:
        rows = pool.run(
            lambda conn: conn.execute(
                "SELECT run_id FROM runs WHERE status = 'running' "
                "AND updated_at < now() - make_interval(secs => %s) ORDER BY updated_at",
                (older_than_s,),
            ).fetchall()
        )
        return [r["run_id"] for r in rows]

    def list_runs(
        self, status: RunStatus | None, limit: int, exclude_label: str | None = None
    ) -> list[RunRecord]:
        rows = pool.run(
            lambda conn: conn.execute(
                f"SELECT {self.COLUMNS} FROM runs "  # noqa: S608 - fixed column list
                "WHERE (%(s)s::text IS NULL OR status = %(s)s) "
                "AND (%(x)s::text IS NULL OR api_key_label <> %(x)s) "
                "ORDER BY updated_at DESC LIMIT %(n)s",
                {"s": status, "n": limit, "x": exclude_label},
            ).fetchall()
        )
        return [RunRecord(**r) for r in rows]

    def audit(self, entry: AuditEntry) -> None:
        pool.run(
            lambda conn: conn.execute(
                "INSERT INTO audit_log (run_id, actor, action, kind, comment, changes, before, after) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    entry.run_id,
                    entry.actor,
                    entry.action,
                    entry.kind,
                    entry.comment,
                    Jsonb(entry.changes) if entry.changes is not None else None,
                    Jsonb(entry.before) if entry.before is not None else None,
                    Jsonb(entry.after) if entry.after is not None else None,
                ),
            )
        )

    def audit_trail(self, run_id: str) -> list[AuditEntry]:
        rows = pool.run(
            lambda conn: conn.execute(
                "SELECT run_id, actor, action, kind, comment, changes, before, after, created_at "
                "FROM audit_log WHERE run_id = %s ORDER BY created_at, id",
                (run_id,),
            ).fetchall()
        )
        return [AuditEntry(**r) for r in rows]


class MemoryRunStore:
    """In-process store for unit tests."""

    def __init__(self) -> None:
        self.runs: dict[str, RunRecord] = {}
        self.dead: list[tuple[str, str, str]] = []
        self.audits: list[AuditEntry] = []
        self._lock = threading.Lock()

    def create(self, rec: RunRecord) -> None:
        self.runs[rec.run_id] = rec

    def get(self, run_id: str) -> RunRecord | None:
        return self.runs.get(run_id)

    def claim_pending(self, run_id: str) -> bool:
        with self._lock:
            rec = self.runs.get(run_id)
            if rec is None or rec.status != "pending_approval":
                return False
            rec.status = "running"
            return True

    def save(
        self,
        run_id: str,
        status: RunStatus,
        *,
        pending: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> None:
        rec = self.runs[run_id]
        rec.status, rec.pending, rec.result, rec.error = status, pending, result, error
        rec.updated_at = datetime.now(UTC)

    def dead_letter(self, run_id: str, stage: str, exc: BaseException) -> None:
        self.dead.append((run_id, stage, type(exc).__name__))

    def stale_running(self, older_than_s: int) -> list[str]:
        now = datetime.now(UTC)
        return [
            r.run_id
            for r in self.runs.values()
            if r.status == "running" and (now - r.updated_at).total_seconds() > older_than_s
        ]

    def list_runs(
        self, status: RunStatus | None, limit: int, exclude_label: str | None = None
    ) -> list[RunRecord]:
        rows = [
            r
            for r in self.runs.values()
            if (status is None or r.status == status) and r.api_key_label != exclude_label
        ]
        return sorted(rows, key=lambda r: r.updated_at, reverse=True)[:limit]

    def audit(self, entry: AuditEntry) -> None:
        self.audits.append(entry)

    def audit_trail(self, run_id: str) -> list[AuditEntry]:
        return [a for a in self.audits if a.run_id == run_id]


class Graph(Protocol):
    def invoke(self, input: Any, config: Any) -> Any: ...
    def get_state(self, config: Any) -> Any: ...


class AgentService:
    def __init__(
        self,
        graph: Graph,
        store: RunStore,
        models_available: Callable[[], bool] = lambda: True,
        notify: Callable[[RunRecord], None] | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.graph = graph
        self.store = store
        self.models_available = models_available
        self.notify = notify
        self.tracer = tracer
        self._pending_inputs: dict[str, dict[str, Any]] = {}  # runs started in the background

    @staticmethod
    def _config(run_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}

    def start(
        self,
        *,
        text: str,
        requester: str,
        api_key_label: str,
        hints: dict[str, Any] | None = None,
        create_po: bool = False,
        run_id: str | None = None,
        today: date | None = None,
        execute: bool = True,
    ) -> RunRecord:
        run_id = run_id or f"run_{uuid.uuid4().hex}"
        self.store.create(
            RunRecord(
                run_id=run_id,
                status="running",
                requester=requester,
                api_key_label=api_key_label,
                request_text=text,
                create_po=create_po,
            )
        )
        initial = {
            "run_id": run_id,
            "text": text,
            "requester": requester,
            "hints": {k: v for k, v in (hints or {}).items() if v not in (None, "")},
            "create_po": create_po,
            "today": (today or datetime.now(UTC).date()).isoformat(),
            "revisions": 0,
            "status": "running",
        }
        if not execute:
            self._pending_inputs[run_id] = initial
            rec = self.store.get(run_id)
            assert rec is not None
            return rec
        return self._drive(run_id, initial, stage="start")

    def run_in_background(self, run_id: str) -> None:
        initial = self._pending_inputs.pop(run_id)
        self._drive(run_id, initial, stage="start")

    def resume(self, run_id: str, answer: dict[str, Any], actor: str | None = None) -> RunRecord:
        """Answer a paused run. `actor` (the authenticated reviewer) overrides answer['reviewer']."""
        rec = self.store.get(run_id)
        if rec is None:
            raise RunNotFoundError(run_id)
        if not self.store.claim_pending(run_id):
            raise RunNotPendingError(f"run {run_id} is {rec.status}, not pending_approval")
        answer = {**answer, "reviewer": actor or answer.get("reviewer") or "reviewer"}
        before = rec.pending or {}
        after = self._drive(run_id, Command(resume=answer), stage="resume")
        before_draft = before.get("draft") or {}
        after_draft = (
            (after.result or {}).get("decision") or (after.pending or {}).get("draft") or {}
        )
        self._audit(
            AuditEntry(
                run_id=run_id,
                actor=answer["reviewer"],
                action=str(answer.get("action")),
                kind=before.get("kind"),
                comment=answer.get("comment") or None,
                changes=diff_fields(before_draft, after_draft)
                + [f"spec.{k}" for k in sorted(answer.get("fields") or {})],
                before={"draft": before_draft, "missing_fields": before.get("missing_fields")},
                after={"status": after.status, "decision": after_draft},
            )
        )
        if self.tracer is not None and before.get("kind") == "review":
            value = {"approve": 1.0, "edit": 0.5, "reject": 0.0}.get(str(answer.get("action")))
            if value is not None:
                self.tracer.score(
                    "reviewer_agreement",
                    value,
                    session_id=run_id,
                    comment=f"{answer['reviewer']}: {answer.get('action')}",
                )
        return after

    def recover(self, older_than_s: int = 120) -> list[str]:
        """Continue runs left 'running' by a crash or restart, from their last checkpoint."""
        resumed = []
        for run_id in self.store.stale_running(older_than_s):
            snapshot = self.graph.get_state(self._config(run_id))
            if not snapshot.values:
                self.store.save(
                    run_id,
                    "failed",
                    error=_error("lost", "The run was interrupted before its first step finished."),
                )
                continue
            logger.info("recovering run", extra={"run_id": run_id, "next": list(snapshot.next)})
            self._drive(run_id, None, stage="recover")
            resumed.append(run_id)
        return resumed

    @contextmanager
    def _traced(self, run_id: str, stage: str) -> Iterator[tuple[str | None, list[Any]]]:
        """Open a Langfuse trace for this step of the run; yields (trace id, graph callbacks)."""
        if self.tracer is None:
            yield None, []
            return
        rec = self.store.get(run_id)
        trace_id = trace_id_for(request_id_var.get())
        try:
            ctx = self.tracer.run(
                name=f"purchase-request:{stage}",
                trace_id=trace_id,
                session_id=run_id,
                user_id=rec.api_key_label if rec else "unknown",
                metadata={"stage": stage, "run_id": run_id},
            )
            callbacks = ctx.__enter__()
        except Exception:
            logger.exception("tracing disabled for this run", extra={"run_id": run_id})
            yield None, []
            return
        try:
            yield trace_id, list(callbacks)
        finally:
            ctx.__exit__(None, None, None)
            self.tracer.flush()

    def _score_trace(self, trace_id: str, values: dict[str, Any]) -> None:
        if self.tracer is None:
            return
        checks = values.get("checks") or {}
        score = (checks.get("groundedness") or {}).get("score")
        if score is not None:
            self.tracer.score("groundedness", float(score), trace_id=trace_id)
        if "passed" in checks:
            self.tracer.score("checks_passed", float(bool(checks["passed"])), trace_id=trace_id)
        if route := values.get("route"):
            self.tracer.score(
                "needs_human",
                float(route.get("mode") == "human"),
                trace_id=trace_id,
                comment="; ".join(route.get("reasons") or [])[:500] or None,
            )

    def _drive(self, run_id: str, payload: Any, stage: str) -> RunRecord:
        with self._traced(run_id, stage) as (trace_id, callbacks):
            rec = self._drive_inner(run_id, payload, stage, callbacks)
            if trace_id is not None:
                try:
                    values = self.graph.get_state(self._config(run_id)).values
                    self._score_trace(trace_id, values)
                except Exception:
                    logger.warning("trace scoring failed", extra={"run_id": run_id})
        return rec

    def _drive_inner(
        self, run_id: str, payload: Any, stage: str, callbacks: list[Any]
    ) -> RunRecord:
        config = self._config(run_id)
        if callbacks:
            config["callbacks"] = callbacks
        try:
            self.graph.invoke(payload, config)
            snapshot = self.graph.get_state(self._config(run_id))
        except LLMUnavailableError as exc:
            self._fail(
                run_id,
                stage,
                exc,
                "model_unavailable",
                "No language model is available right now. Try again later.",
            )
        except Exception as exc:
            logger.exception("run failed", extra={"run_id": run_id, "stage": stage})
            self._fail(
                run_id, stage, exc, "run_failed", "The run failed and was stored for investigation."
            )
        else:
            if snapshot.interrupts:
                pending = {
                    "interrupt_id": snapshot.interrupts[0].id,
                    **snapshot.interrupts[0].value,
                }
                self.store.save(run_id, "pending_approval", pending=pending)
                self._audit(
                    AuditEntry(
                        run_id=run_id,
                        actor="agent",
                        action="paused",
                        kind=pending.get("kind"),
                        comment="; ".join(pending.get("reasons") or pending.get("questions") or []),
                    )
                )
            else:
                values = snapshot.values
                status: RunStatus = values.get("status") or "completed"
                self.store.save(run_id, status, result=values.get("result"))
                if stage != "resume":
                    self._audit(AuditEntry(run_id=run_id, actor="agent", action=f"auto_{status}"))
        rec = self.store.get(run_id)
        assert rec is not None
        if rec.status == "pending_approval" and self.notify is not None:
            try:
                self.notify(rec)
            except Exception:
                logger.exception("review notification failed", extra={"run_id": run_id})
        return rec

    def _audit(self, entry: AuditEntry) -> None:
        try:
            self.store.audit(entry)
        except Exception:
            logger.exception("audit write failed", extra={"run_id": entry.run_id})

    def _fail(self, run_id: str, stage: str, exc: BaseException, code: str, message: str) -> None:
        self.store.save(run_id, "failed", error=_error(code, message, stage=stage))
        try:
            self.store.dead_letter(run_id, stage, exc)
        except Exception:
            logger.exception("could not write dead letter", extra={"run_id": run_id})


def diff_fields(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Top-level decision fields that differ (what a reviewer's edit changed)."""
    if not before or not after:
        return []
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **extra}


ErrorCode = Literal["model_unavailable", "run_failed", "lost"]
