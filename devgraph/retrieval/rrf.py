"""Reciprocal Rank Fusion (RRF) for combining heterogeneous ranked lists."""

from __future__ import annotations

from devgraph.models import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedChunk]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists using RRF(d) = sum_r w_r / (k + rank_r(d))."""
    weights = weights or {}
    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}
    sources_by_id: dict[str, list[str]] = {}

    for list_name, items in ranked_lists.items():
        w = float(weights.get(list_name, 1.0))
        for rank, item in enumerate(items, start=1):
            nid = item.node_id
            fused_scores[nid] = fused_scores.get(nid, 0.0) + w / (k + rank)
            if nid not in chunks_by_id:
                chunks_by_id[nid] = item.model_copy(deep=True)
                sources_by_id[nid] = list(item.sources)
                if list_name not in sources_by_id[nid]:
                    sources_by_id[nid].append(list_name)
            else:
                for src in item.sources:
                    if src not in sources_by_id[nid]:
                        sources_by_id[nid].append(src)
                if list_name not in sources_by_id[nid]:
                    sources_by_id[nid].append(list_name)

    results: list[RetrievedChunk] = []
    for nid, score in fused_scores.items():
        chunk = chunks_by_id[nid]
        chunk.score = round(score, 6)
        chunk.sources = sources_by_id[nid]
        results.append(chunk)

    results.sort(key=lambda c: c.score, reverse=True)
    return results
