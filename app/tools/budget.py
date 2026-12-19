"""get_budget: mock internal budget service backed by data/mock/budgets.json."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, StringConstraints

from app.tools.base import ToolContext, ToolNotFoundError, ToolSpec

BUDGETS_PATH = Path("data/mock/budgets.json")

CostCenter = Annotated[
    str,
    # Normalize before the pattern check: " cc-1001 " is a valid way to write CC-1001.
    BeforeValidator(lambda v: v.strip().upper() if isinstance(v, str) else v),
    StringConstraints(pattern=r"^CC-\d{4}$"),
]


class GetBudgetInput(BaseModel):
    cost_center: CostCenter = Field(description="Cost center id, e.g. CC-1001")


class GetBudgetOutput(BaseModel):
    cost_center: str
    name: str
    owner: str
    fiscal_year: int
    currency: str
    annual_budget: float
    spent: float
    committed: float
    remaining: float


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    return json.loads(BUDGETS_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def known_cost_centers() -> dict[str, str]:
    return {cc: row["name"] for cc, row in _data()["cost_centers"].items()}


def get_budget(args: GetBudgetInput, ctx: ToolContext) -> GetBudgetOutput:
    data = _data()
    row = data["cost_centers"].get(args.cost_center)
    if row is None:
        known = ", ".join(sorted(data["cost_centers"]))
        raise ToolNotFoundError(f"Unknown cost center {args.cost_center}. Known: {known}")
    remaining = row["annual_budget"] - row["spent"] - row["committed"]
    return GetBudgetOutput(
        cost_center=args.cost_center,
        name=row["name"],
        owner=row["owner"],
        fiscal_year=data["fiscal_year"],
        currency=data["currency"],
        annual_budget=row["annual_budget"],
        spent=row["spent"],
        committed=row["committed"],
        remaining=remaining,
    )


GET_BUDGET = ToolSpec(
    name="get_budget",
    description=(
        "Look up a cost center's live budget in EUR: annual budget, spent, open commitments and "
        "remaining. A request must fit within the remaining budget."
    ),
    input_model=GetBudgetInput,
    output_model=GetBudgetOutput,
    fn=get_budget,
)
