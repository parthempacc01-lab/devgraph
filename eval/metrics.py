"""Evaluation metrics: Recall@5, MRR, Faithfulness, Abstention Accuracy, and p95 latency."""

from __future__ import annotations

import math

from devgraph.models import QueryResponse, RetrievedChunk


def _chunk_matches_target(chunk: RetrievedChunk, expected_targets: list[str]) -> bool:
    sym = chunk.symbol_name.lower()
    qname = chunk.qualified_name.lower()
    fpath = chunk.file_path.replace("\\", "/").lower()
    nid = chunk.node_id.lower()

    for target in expected_targets:
        t = target.lower()
        if t == sym or t == qname or t == nid or t == fpath:
            return True
        if t in nid or t in qname:
            return True
        # For commit targets like "a1b2c3d"
        if any(str(rc.get("short_hash", "")).lower() == t for rc in chunk.recent_commits):
            return True
    return False


def recall_at_k(chunks: list[RetrievedChunk], expected_targets: list[str], k: int = 5) -> float:
    if not expected_targets:
        return 1.0
    top = chunks[:k]
    hits = 0
    for target in expected_targets:
        if any(_chunk_matches_target(c, [target]) for c in top):
            hits += 1
    return hits / len(expected_targets)


def reciprocal_rank(chunks: list[RetrievedChunk], expected_targets: list[str]) -> float:
    if not expected_targets:
        return 1.0
    for rank, chunk in enumerate(chunks, start=1):
        if _chunk_matches_target(chunk, expected_targets):
            return 1.0 / rank
    return 0.0


def faithfulness_score(response: QueryResponse, expected_abstain: bool) -> float:
    """Measure citation grounding and abstention fidelity."""
    if expected_abstain:
        return 1.0 if response.abstained else 0.0
    if response.abstained:
        return 0.0
    if not response.citations:
        return 0.5
    verified = sum(1 for c in response.citations if c.verified)
    return verified / len(response.citations)


def percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)
