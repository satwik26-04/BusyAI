"""check_vendor_risk: mock vendor risk service backed by data/mock/vendors.json.

Names are matched after removing legal suffixes and punctuation, with a strict fuzzy fallback for
small typos. An unmatched name is reported as an unknown vendor that needs onboarding; it is never
guessed onto a similar approved vendor.
"""

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.tools.base import ToolContext, ToolSpec

VENDORS_PATH = Path("data/mock/vendors.json")
FUZZY_CUTOFF = 0.88
_SUFFIXES = re.compile(
    r"\b(gmbh|b\.?v\.?|ltd|limited|inc|llc|s\.?r\.?l\.?|ag|plc|co|corp|corporation|company)\b\.?"
)


class CheckVendorRiskInput(BaseModel):
    vendor_name: str = Field(min_length=1, max_length=120, description="Vendor name as written")


class CheckVendorRiskOutput(BaseModel):
    query: str
    matched: bool
    vendor_id: str | None = None
    name: str | None = None
    status: Literal["approved", "blocked", "unknown"]
    risk_rating: Literal["low", "medium", "high", "blocked", "unknown"]
    risk_score: int | None = None
    watch_list: bool = False
    framework_agreement: str | None = None
    invoice_currency: str | None = None
    requires_onboarding: bool = False
    notes: str | None = None


def normalize(name: str) -> str:
    name = _SUFFIXES.sub(" ", name.casefold())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name).split())


@lru_cache(maxsize=1)
def _index() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    vendors: list[dict[str, Any]] = json.loads(VENDORS_PATH.read_text(encoding="utf-8"))["vendors"]
    index: dict[str, dict[str, Any]] = {}
    for v in vendors:
        for alias in [v["name"], v["legal_name"], *v["aliases"]]:
            index[normalize(alias)] = v
    return index, vendors


def find_vendor(name: str) -> dict[str, Any] | None:
    index, _ = _index()
    key = normalize(name)
    if key in index:
        return index[key]
    close = difflib.get_close_matches(key, list(index), n=1, cutoff=FUZZY_CUTOFF)
    return index[close[0]] if close else None


def check_vendor_risk(args: CheckVendorRiskInput, ctx: ToolContext) -> CheckVendorRiskOutput:
    vendor = find_vendor(args.vendor_name)
    if vendor is None:
        return CheckVendorRiskOutput(
            query=args.vendor_name,
            matched=False,
            status="unknown",
            risk_rating="unknown",
            requires_onboarding=True,
            notes="Not on the approved vendor list; onboarding is required before any order.",
        )
    return CheckVendorRiskOutput(
        query=args.vendor_name,
        matched=True,
        vendor_id=vendor["id"],
        name=vendor["name"],
        status=vendor["status"],
        risk_rating=vendor["risk_rating"],
        risk_score=vendor["risk_score"],
        watch_list=vendor["watch_list"],
        framework_agreement=vendor["framework_agreement"],
        invoice_currency=vendor["invoice_currency"],
        notes=vendor["notes"],
    )


CHECK_VENDOR_RISK = ToolSpec(
    name="check_vendor_risk",
    description=(
        "Check a vendor's approval status and risk rating (low, medium, high, blocked or unknown), "
        "watch-list flag and framework agreement."
    ),
    input_model=CheckVendorRiskInput,
    output_model=CheckVendorRiskOutput,
    fn=check_vendor_risk,
)


def known_vendor_aliases() -> dict[str, list[str]]:
    """Canonical vendor name -> every way it may be written (used by the entities check)."""
    _, vendors = _index()
    return {v["name"]: [v["name"], v["legal_name"], *v["aliases"]] for v in vendors}
