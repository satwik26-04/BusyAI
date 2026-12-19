"""The tool set the agent can use, and a process-wide runner (shared circuit breakers)."""

from functools import lru_cache
from typing import Any

from app.tools.base import ToolRunner, ToolSpec
from app.tools.budget import GET_BUDGET
from app.tools.fx import CONVERT_CURRENCY
from app.tools.purchase_orders import CREATE_PURCHASE_ORDER
from app.tools.vendors import CHECK_VENDOR_RISK

READ_ONLY_TOOLS: list[ToolSpec[Any, Any]] = [CONVERT_CURRENCY, GET_BUDGET, CHECK_VENDOR_RISK]
ALL_TOOLS: list[ToolSpec[Any, Any]] = [*READ_ONLY_TOOLS, CREATE_PURCHASE_ORDER]


@lru_cache(maxsize=1)
def get_runner() -> ToolRunner:
    return ToolRunner(ALL_TOOLS)
