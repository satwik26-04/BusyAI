"""Internal mock services (budget, vendor risk, FX) exposed over HTTP for demos and debugging.

The agent calls the same tool functions in-process through the ToolRunner, so these routes show
exactly what the agent sees, including timeouts, retries and circuit-breaker errors.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from app.api.deps import SettingsDep, require_api_key
from app.tools.base import ToolContext, ToolOutcome
from app.tools.registry import get_runner

router = APIRouter(
    prefix="/internal", tags=["internal tools"], dependencies=[Depends(require_api_key)]
)


def _call(name: str, args: dict[str, Any], settings: SettingsDep) -> ToolOutcome:
    return get_runner().call(name, args, ToolContext(settings=settings))


@router.get("/budgets/{cost_center}", response_model=ToolOutcome)
def budget(cost_center: str, settings: SettingsDep) -> ToolOutcome:
    return _call("get_budget", {"cost_center": cost_center}, settings)


@router.get("/vendors/risk", response_model=ToolOutcome)
def vendor_risk(
    settings: SettingsDep, name: Annotated[str, Query(min_length=1, max_length=120)]
) -> ToolOutcome:
    return _call("check_vendor_risk", {"vendor_name": name}, settings)


@router.get("/fx", response_model=ToolOutcome)
def fx(
    settings: SettingsDep,
    amount: Annotated[float, Query(gt=0)],
    from_currency: Annotated[str, Query(alias="from", min_length=3, max_length=3)],
    to_currency: Annotated[str, Query(alias="to", min_length=3, max_length=3)] = "EUR",
) -> ToolOutcome:
    return _call(
        "convert_currency",
        {"amount": amount, "from_currency": from_currency, "to_currency": to_currency},
        settings,
    )
