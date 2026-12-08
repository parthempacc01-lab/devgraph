"""Query classifier and symbol-entity extractor for routing GraphRAG retrieval."""

from __future__ import annotations

import re

from devgraph.models import QueryCategory

STRUCTURAL_PATTERNS = re.compile(
    r"\b(what breaks|blast radius|impact|affected|callers|calls|called by|depends on|"
    r"dependencies|downstream|upstream|inherits|subclass|circular|coupled)\b",
    re.IGNORECASE,
)

TEMPORAL_PATTERNS = re.compile(
    r"\b(why was|when was|recent|recently|commit|commits|history|changed|modified|"
    r"regression|author|who changed|last change|diff|introduced|fix)\b",
    re.IGNORECASE,
)

SYMBOL_PATTERNS = re.compile(
    r"\b(where is|find symbol|definition of|signature of|show me|locate)\b",
    re.IGNORECASE,
)

BACKTICK_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`")
SNAKE_OR_CAMEL_RE = re.compile(
    r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b"
)


def extract_target_symbols(query: str) -> list[str]:
    """Extract likely code identifiers (backticked, snake_case, CamelCase) from query."""
    found: list[str] = []
    for match in BACKTICK_RE.findall(query):
        if match not in found:
            found.append(match)
    for match in SNAKE_OR_CAMEL_RE.findall(query):
        if match not in found:
            found.append(match)
    return found


def classify_query(query: str) -> QueryCategory:
    """Route incoming queries into STRUCTURAL, TEMPORAL, SYMBOL, or CONCEPTUAL."""
    if STRUCTURAL_PATTERNS.search(query):
        return QueryCategory.STRUCTURAL
    if TEMPORAL_PATTERNS.search(query):
        return QueryCategory.TEMPORAL
    targets = extract_target_symbols(query)
    if SYMBOL_PATTERNS.search(query) or (targets and len(query.split()) <= 8):
        return QueryCategory.SYMBOL
    return QueryCategory.CONCEPTUAL
