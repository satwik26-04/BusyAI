"""Ping reviewers on Discord or Slack when a run waits for a person. Never blocks or fails a run."""

import logging
import threading
from typing import Any
from urllib.parse import urlparse

import httpx

from app.graph.service import RunRecord
from app.settings import Settings

logger = logging.getLogger(__name__)

KIND_LABELS = {
    "review": "needs a review",
    "clarification": "needs more information",
    "confirm_purchase_order": "needs a purchase order confirmation",
}


def build_message(rec: RunRecord, base_url: str) -> str:
    pending = rec.pending or {}
    draft = pending.get("draft") or {}
    spec = pending.get("spec") or (rec.result or {}).get("request") or {}
    what = KIND_LABELS.get(str(pending.get("kind")), "is waiting")
    lines = [f"Purchase request {what}: {rec.request_text[:160]}"]
    if spec.get("vendor") or spec.get("amount"):
        lines.append(
            f"{spec.get('vendor') or '?'} · {spec.get('amount') or '?'} {spec.get('currency') or ''}".strip()
        )
    if draft.get("recommendation"):
        lines.append(f"Draft recommendation: {draft['recommendation']}")
    reasons = pending.get("reasons") or pending.get("questions") or []
    lines += [f"- {r}" for r in reasons[:4]]
    lines.append(f"{base_url.rstrip('/')}/review/{rec.run_id}")
    return "\n".join(lines)


def payload_for(url: str, message: str) -> dict[str, Any]:
    host = urlparse(url).hostname or ""
    if host.endswith("discord.com") or host.endswith("discordapp.com"):
        return {"content": message[:1900], "allowed_mentions": {"parse": []}}
    return {"text": message}  # Slack and most other incoming webhooks


def make_notifier(settings: Settings) -> Any:
    if settings.review_webhook_url is None:
        return None
    url = settings.review_webhook_url.get_secret_value()

    def send(rec: RunRecord) -> None:
        body = payload_for(url, build_message(rec, settings.public_base_url))

        def post() -> None:
            try:
                httpx.post(url, json=body, timeout=5).raise_for_status()
            except httpx.HTTPError as exc:
                logger.warning("review webhook failed", extra={"error": type(exc).__name__})

        threading.Thread(target=post, daemon=True, name="notify").start()

    return send
