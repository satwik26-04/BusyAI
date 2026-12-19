"""Citation check: every claim cites something, and every cited chunk was retrieved in this run."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CitationReport:
    passed: bool
    uncited_claims: list[int] = field(default_factory=list)
    unknown_chunk_ids: list[str] = field(default_factory=list)
    unknown_tool_refs: list[str] = field(default_factory=list)
    no_kb_citation: bool = False

    def problems(self) -> list[str]:
        out = []
        if self.uncited_claims:
            out.append(f"claims {self.uncited_claims} cite no source or tool")
        if self.unknown_chunk_ids:
            out.append(f"cited chunk ids that were not retrieved: {self.unknown_chunk_ids}")
        if self.unknown_tool_refs:
            out.append(f"referenced tools that did not return a result: {self.unknown_tool_refs}")
        if self.no_kb_citation:
            out.append("no claim cites the knowledge base")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "problems": self.problems()}


def check_citations(
    draft: dict[str, Any], retrieved_ids: set[str], ok_tools: set[str]
) -> CitationReport:
    uncited, unknown_ids, unknown_tools = [], [], []
    any_kb = False
    for i, reason in enumerate(draft.get("reasons", [])):
        cites = reason.get("citations") or []
        tools = reason.get("tool_refs") or []
        if not cites and not tools:
            uncited.append(i)
        for cid in cites:
            if cid in retrieved_ids:
                any_kb = True
            elif cid not in unknown_ids:
                unknown_ids.append(cid)
        for tool in tools:
            if tool not in ok_tools and tool not in unknown_tools:
                unknown_tools.append(tool)
    report = CitationReport(
        passed=True,
        uncited_claims=uncited,
        unknown_chunk_ids=unknown_ids,
        unknown_tool_refs=unknown_tools,
        # A decision on a purchase must rest on policy, not only on tool numbers.
        no_kb_citation=draft.get("recommendation") in ("approve", "reject") and not any_kb,
    )
    report.passed = not report.problems()
    return report
