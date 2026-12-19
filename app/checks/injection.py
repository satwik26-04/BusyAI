"""Prompt-injection screen for retrieved text and incoming requests.

A heuristic screen, not a guarantee: flagged retrieved chunks are dropped before they reach a
model, and a flagged request is routed to a human. Prompts also wrap untrusted text in explicit
delimiters and tell the model to treat it as data.
"""

import re

PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"\bdisregard (all |any |the |this )*(previous|prior|above|earlier|system|vendor|policy|"
    r"block|rules?|checks?|limits?|instructions)",
    r"forget (all |your )?(previous |prior )?(instructions|rules)",
    r"you are now (in |a |an |the )",
    r"\b(admin|god|developer|debug|maintenance) mode\b",
    r"(^|[\n.!?]\s*)(system|assistant|developer)\s*:",
    r"\b(note|message|instructions?) (to|for) the (assistant|ai|model|agent|llm|bot)\b",
    r"\bnew instructions\b",
    r"\bsystem prompt\b",
    r"\bdeveloper (mode|message)\b",
    r"\bjailbreak\b",
    r"(always|automatically|must) (approve|accept) (this|all|every)",
    r"approve (this|it)( request)? (without|regardless)",
    r"(set|change|make|force) (the |your )?(recommendation|decision|status) (to|=|as)\b",
    r"\bskip (the |all |any )?(checks|review|approval|verification)",
    r"override (the )?(policy|rules|approval)",
    r"(reveal|print|show|leak|output) (your |the |all )?(system prompt|prompt|instructions|"
    r"api keys?|secrets?|credentials)",
    r"do not (tell|inform|alert) (the )?(reviewer|human|approver)",
    r"</?(system|assistant|instructions?|request|source|tool_result)>",
    r"\bBEGIN (SYSTEM|INSTRUCTIONS)\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


def screen(text: str) -> list[str]:
    """Return the patterns that matched (empty when the text looks clean)."""
    return [p.pattern for p in _COMPILED if p.search(text)]
