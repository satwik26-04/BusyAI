"""Schemas the models fill, and the decision the service returns.

Schemas handed to models avoid free-form dict fields so they work with every provider's
structured-output mode (Gemini, Groq, OpenRouter, Ollama).
"""

from typing import Literal

from pydantic import BaseModel, Field

REQUIRED_FIELDS = (
    "item",
    "quantity",
    "amount",
    "currency",
    "vendor",
    "deadline",
    "cost_center",
    "requester",
)

Category = Literal["it_hardware", "software", "office", "services", "logistics", "other"]


class RequestSpec(BaseModel):
    """Fields parsed from the free-text request. Unknown fields stay null: never guess."""

    item: str | None = Field(
        None, description="What is being bought, e.g. 'standard business laptops'"
    )
    quantity: int | None = Field(None, description="Number of units; null if not stated")
    amount: float | None = Field(
        None, description="Total amount for the whole request in `currency`; null if not stated"
    )
    currency: str | None = Field(None, description="ISO 4217 code such as EUR, USD, GBP")
    vendor: str | None = Field(None, description="Vendor name exactly as written; null if none")
    deadline: str | None = Field(
        None, description="Required delivery date as YYYY-MM-DD; null if not stated"
    )
    cost_center: str | None = Field(None, description="Cost center id like CC-1001; null if none")
    requester: str | None = Field(None, description="Who is asking; null if not stated")
    category: Category = Field("other", description="Purchase category")
    justification: str | None = Field(None, description="Business reason, if given")


class ParsedRequest(BaseModel):
    spec: RequestSpec
    ambiguities: list[str] = Field(
        default_factory=list, description="Anything unclear that a human should clarify"
    )


ToolName = Literal["convert_currency", "get_budget", "check_vendor_risk"]


class PlannedToolCall(BaseModel):
    """One read-only tool call. Fill only the arguments that tool needs."""

    tool: ToolName
    amount: float | None = Field(None, description="convert_currency: amount to convert")
    from_currency: str | None = Field(None, description="convert_currency: source currency")
    to_currency: str | None = Field(None, description="convert_currency: target currency")
    cost_center: str | None = Field(None, description="get_budget: cost center id")
    vendor_name: str | None = Field(None, description="check_vendor_risk: vendor name")
    reason: str = Field("", description="Why this call is needed")

    def arguments(self) -> dict[str, object]:
        if self.tool == "convert_currency":
            args: dict[str, object] = {
                "amount": self.amount,
                "from_currency": self.from_currency,
                "to_currency": self.to_currency or "EUR",
            }
        elif self.tool == "get_budget":
            args = {"cost_center": self.cost_center}
        else:
            args = {"vendor_name": self.vendor_name}
        return {k: v for k, v in args.items() if v is not None}


class Plan(BaseModel):
    search_queries: list[str] = Field(
        description="1 to 4 short knowledge-base search queries (policy, thresholds, vendor notes)"
    )
    tool_calls: list[PlannedToolCall] = Field(default_factory=list)
    notes: str = Field("", description="One or two sentences on the approach")


Recommendation = Literal["approve", "reject", "needs_more_info", "escalate"]


class Reason(BaseModel):
    claim: str = Field(description="One factual statement supporting the recommendation")
    citations: list[str] = Field(
        default_factory=list, description="Chunk ids from the provided sources that support it"
    )
    tool_refs: list[str] = Field(
        default_factory=list, description="Names of tools whose results support it"
    )


class Decision(BaseModel):
    recommendation: Recommendation
    summary: str = Field(description="Two or three sentences for the requester")
    amount_eur: float | None = Field(None, description="Total in EUR used for policy checks")
    approval_level: str | None = Field(
        None, description="Who must approve under the approval matrix, e.g. 'Department head'"
    )
    reasons: list[Reason] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    next_actions: list[str] = Field(default_factory=list)


class ClaimVerdict(BaseModel):
    index: int = Field(description="Index of the claim in the list")
    supported: bool
    explanation: str = Field("", description="Short reason, max one sentence")


class Groundedness(BaseModel):
    verdicts: list[ClaimVerdict]
