"""convert_currency: ECB reference rates from the free Frankfurter API (no key needed).

FX_MODE=fixture uses data/mock/fx_rates.json instead, so tests and offline evals are deterministic.
"""

import json
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, Field, StringConstraints

from app.tools.base import ToolContext, ToolError, ToolSpec

Currency = Annotated[str, StringConstraints(pattern=r"^[A-Za-z]{3}$", to_upper=True)]

FRANKFURTER_URL = "https://api.frankfurter.dev/v1/latest"
FIXTURE_PATH = Path("data/mock/fx_rates.json")
CACHE_TTL_S = 3600


class ConvertCurrencyInput(BaseModel):
    amount: float = Field(gt=0, le=1e9, description="Amount in the source currency")
    from_currency: Currency = Field(description="ISO 4217 code, e.g. USD")
    to_currency: Currency = Field(default="EUR", description="ISO 4217 code; EUR by default")


class ConvertCurrencyOutput(BaseModel):
    amount: float
    from_currency: str
    to_currency: str
    converted_amount: float
    rate: float
    rate_date: str
    source: Literal["ecb-frankfurter", "fixture", "identity"]


_cache: dict[tuple[str, str], tuple[float, float, str]] = {}
_cache_lock = threading.Lock()


@lru_cache(maxsize=1)
def _fixture() -> dict[str, object]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _fixture_rate(base: str, quote: str) -> tuple[float, str]:
    data = _fixture()
    rates: dict[str, float] = {"EUR": 1.0, **data["rates"]}  # type: ignore[dict-item]
    if base not in rates or quote not in rates:
        raise ToolError(f"No fixture rate for {base}->{quote}")
    # Fixture rates are units per 1 EUR.
    return rates[quote] / rates[base], str(data["date"])


def _live_rate(base: str, quote: str, timeout_s: float) -> tuple[float, str]:
    key = (base, quote)
    now = time.monotonic()
    with _cache_lock:
        if (hit := _cache.get(key)) and now - hit[0] < CACHE_TTL_S:
            return hit[1], hit[2]
    try:
        response = httpx.get(
            FRANKFURTER_URL, params={"base": base, "symbols": quote}, timeout=timeout_s
        )
    except httpx.HTTPError as exc:
        raise ToolError(
            f"Currency service unreachable ({type(exc).__name__})", retryable=True
        ) from exc
    if response.status_code == 404:
        raise ToolError(f"Unsupported currency pair {base}->{quote}")
    if response.status_code == 429 or response.status_code >= 500:
        raise ToolError(f"Currency service error {response.status_code}", retryable=True)
    if response.status_code != 200:
        raise ToolError(f"Currency service returned {response.status_code}")
    body = response.json()
    try:
        rate = float(body["rates"][quote])
        date = str(body["date"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ToolError("Currency service returned an unexpected payload", retryable=True) from exc
    with _cache_lock:
        _cache[key] = (now, rate, date)
    return rate, date


def convert_currency(args: ConvertCurrencyInput, ctx: ToolContext) -> ConvertCurrencyOutput:
    base, quote = args.from_currency, args.to_currency
    if base == quote:
        rate, date, source = 1.0, time.strftime("%Y-%m-%d"), "identity"
    elif ctx.settings.fx_mode == "fixture":
        rate, date = _fixture_rate(base, quote)
        source = "fixture"
    else:
        rate, date = _live_rate(base, quote, timeout_s=8.0)
        source = "ecb-frankfurter"
    return ConvertCurrencyOutput(
        amount=args.amount,
        from_currency=base,
        to_currency=quote,
        converted_amount=round(args.amount * rate, 2),
        rate=round(rate, 6),
        rate_date=date,
        source=source,
    )


CONVERT_CURRENCY = ToolSpec(
    name="convert_currency",
    description=(
        "Convert an amount between currencies at the ECB reference rate. Use it whenever the "
        "request is not in EUR: approval levels, quote thresholds and budgets are all in EUR."
    ),
    input_model=ConvertCurrencyInput,
    output_model=ConvertCurrencyOutput,
    fn=convert_currency,
)
