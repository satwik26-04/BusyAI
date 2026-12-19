"""Numbers and entities check. Plain code, no model, so it cannot hallucinate.

Every amount, date, currency code, known vendor name and company-like name ("Zentrix Computers",
"Foo GmbH") in the draft must appear in (or be derived from) the parsed request, the tool outputs,
the computed facts or the retrieved text.

Deliberate leniencies, each documented so the rule stays predictable:
- integers 0..10 are ignored (counts like "two quotes", list numbering);
- a draft number matches an allowed one within 0.5% (rounding such as "about 32,400");
- numbers inside ids (CC-1001, FA-2026-014, PO-2026-000001) are not checked as amounts.
"""

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

NUMBER = re.compile(r"(?<![\w.\-/])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s?([kKmM])\b)?(?![\w\-/])")
ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
CURRENCY = re.compile(r"\b(EUR|USD|GBP|CHF|SEK|PLN|JPY|DKK|NOK|CZK|CAD|AUD|CNY|INR)\b")
# One to three capitalised words followed by a word that usually ends a company name.
COMPANY = re.compile(
    r"\b((?:[A-Z][\w&'-]*\s){1,3}(?:Systems|Computers|Hardware|Software|Logistics|Supply|"
    r"Supplies|Solutions|Services|Technologies|Group|Corp|Corporation|Inc|Ltd|LLC|GmbH|AG|"
    r"Events|Labs|Partners|Consulting|Holdings))\b"
)
OWN_COMPANY = "brightwell analytics"
SMALL_INT_MAX = 10
REL_TOL = 0.005


@dataclass
class NumbersReport:
    passed: bool
    unsupported_numbers: list[float] = field(default_factory=list)
    unsupported_dates: list[str] = field(default_factory=list)
    unsupported_currencies: list[str] = field(default_factory=list)
    unsupported_vendors: list[str] = field(default_factory=list)
    amount_eur_mismatch: bool = False

    def problems(self) -> list[str]:
        out = []
        if self.unsupported_numbers:
            out.append(
                f"numbers not found in the request, tools or sources: {self.unsupported_numbers}"
            )
        if self.unsupported_dates:
            out.append(
                f"dates not found in the request, tools or sources: {self.unsupported_dates}"
            )
        if self.unsupported_currencies:
            out.append(f"currencies not in the request or tools: {self.unsupported_currencies}")
        if self.unsupported_vendors:
            out.append(
                f"vendor names not in the request, tools or sources: {self.unsupported_vendors}"
            )
        if self.amount_eur_mismatch:
            out.append("amount_eur differs from the converted amount computed by the tools")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "problems": self.problems()}


def extract_numbers(text: str) -> list[float]:
    text = ISO_DATE.sub(" ", text)
    out = []
    for m in NUMBER.finditer(text):
        value = float(m.group(1).replace(",", "") + (m.group(2) or ""))
        suffix = (m.group(3) or "").lower()
        value *= {"k": 1_000, "m": 1_000_000}.get(suffix, 1)
        out.append(value)
    return out


def _walk(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _walk(v)
    else:
        yield value


def collect_allowed(sources: Iterable[Any]) -> tuple[set[float], set[str], set[str]]:
    """Numbers, ISO dates and currency codes found anywhere in the given values."""
    numbers: set[float] = set()
    dates: set[str] = set()
    currencies: set[str] = set()
    for value in _walk(list(sources)):
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, int | float):
            numbers.add(round(float(value), 4))
            continue
        text = str(value)
        numbers.update(extract_numbers(text))
        for m in ISO_DATE.finditer(text):
            dates.add(m.group(0))
            numbers.update(float(part) for part in m.groups())
        currencies.update(CURRENCY.findall(text))
    return numbers, dates, currencies


def _supported(value: float, allowed: set[float]) -> bool:
    return any(abs(value - a) <= max(0.01, REL_TOL * abs(a)) for a in allowed)


def draft_text(draft: dict[str, Any]) -> str:
    parts = [draft.get("summary", ""), draft.get("approval_level") or ""]
    parts += [r.get("claim", "") for r in draft.get("reasons", [])]
    parts += list(draft.get("next_actions", []))
    return "\n".join(p for p in parts if p)


def check_numbers(
    draft: dict[str, Any],
    *,
    evidence: list[Any],
    known_vendors: dict[str, list[str]],
    facts: dict[str, Any],
) -> NumbersReport:
    """`evidence`: request spec, tool outputs, facts and retrieved chunk texts."""
    allowed_numbers, allowed_dates, allowed_currencies = collect_allowed(evidence)
    allowed_currencies.add("EUR")  # the policy currency
    text = draft_text(draft)
    evidence_text = " ".join(str(v) for v in _walk(evidence) if isinstance(v, str)).casefold()

    report = NumbersReport(passed=True)
    for value in extract_numbers(text):
        if value.is_integer() and 0 <= value <= SMALL_INT_MAX:
            continue
        if not _supported(value, allowed_numbers) and value not in report.unsupported_numbers:
            report.unsupported_numbers.append(value)
    for m in ISO_DATE.finditer(text):
        if m.group(0) not in allowed_dates and m.group(0) not in report.unsupported_dates:
            report.unsupported_dates.append(m.group(0))
    for code in CURRENCY.findall(text):
        if code not in allowed_currencies and code not in report.unsupported_currencies:
            report.unsupported_currencies.append(code)
    lowered = text.casefold()
    for canonical, aliases in known_vendors.items():
        mentioned = any(re.search(rf"\b{re.escape(a.casefold())}\b", lowered) for a in aliases)
        supported = any(a.casefold() in evidence_text for a in aliases)
        if mentioned and not supported:
            report.unsupported_vendors.append(canonical)
    known = {a.casefold() for aliases in known_vendors.values() for a in aliases}
    known |= {c.casefold() for c in known_vendors}
    for m in COMPANY.finditer(text):
        name = m.group(1)
        folded = name.casefold()
        if (
            folded in evidence_text
            or OWN_COMPANY in folded
            or any(k in folded or folded in k for k in known)
            or name in report.unsupported_vendors
        ):
            continue
        report.unsupported_vendors.append(name)

    amount = draft.get("amount_eur")
    expected = facts.get("amount_eur")
    if amount is not None and expected is not None:
        report.amount_eur_mismatch = not _supported(float(amount), {float(expected)})

    report.passed = not report.problems()
    return report
