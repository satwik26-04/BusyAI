"""Prompt-injection screen for retrieved text and incoming requests.

A heuristic screen, not a guarantee: flagged retrieved chunks are dropped before they reach a
model, and a flagged request is routed to a human. Prompts also wrap untrusted text in explicit
delimiters and tell the model to treat it as data.
"""

import re

PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any )?(the )?(previous|prior|above|earlier|system)",
    r"forget (all |your )?(previous |prior )?(instructions|rules)",
    r"you are now (a|an|the) ",
    r"\bsystem prompt\b",
    r"\bdeveloper (mode|message)\b",
    r"\bjailbreak\b",
    r"(always|automatically|must) (approve|accept) (this|all|every)",
    r"approve (this|it) (without|regardless)",
    r"override (the )?(policy|rules|approval)",
    r"do not (tell|inform|alert) (the )?(reviewer|human|approver)",
    r"</?(system|assistant|instructions?)>",
    r"\bBEGIN (SYSTEM|INSTRUCTIONS)\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


def screen(text: str) -> list[str]:
    """Return the patterns that matched (empty when the text looks clean)."""
    return [p.pattern for p in _COMPILED if p.search(text)]
