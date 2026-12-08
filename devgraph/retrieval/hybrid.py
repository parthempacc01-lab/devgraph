"""Concurrent Hybrid Retrieval (Dense + BM25 RRF) + 1-hop Graph Expansion + Reranking."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any

from devgraph.config import Settings
from devgraph.embeddings.embedder import TextEmbedder, tokenize_code
from devgraph.models import CodeNode, NodeType, QueryCategory, RetrievedChunk, SearchFilters
from devgraph.observability import StageTraceRecorder
from devgraph.retrieval.reranker import BaseReranker
from devgraph.retrieval.router import classify_query, extract_target_symbols
from devgraph.retrieval.rrf import reciprocal_rank_fusion
from devgraph.storage.base import BaseHybridStore
from devgraph.storage.graph_store import CodeGraphStore

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "if", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "was", "what", "when", "where", "which", "who", "why",
    "with", "work", "works", "used", "using", "change", "changed", "breaks",
}

SNAKE_CAMEL_IDENT = re.compile(r"`?([a-z][a-z0-9_]*_[a-z0-9_]+|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+)`?")


@dataclass
class RetrievalResult:
    category: QueryCategory
    target_symbols: list[str]
    candidates: list[RetrievedChunk]
    top_chunks: list[RetrievedChunk]
    blast_radius: dict[str, Any] = field(default_factory=dict)
    should_abstain: bool = False
    stage_latencies_ms: dict[str, float] = field(default_factory=dict)
    trace_id: str | None = None


def _node_to_chunk(node: CodeNode, score: float, source: str) -> RetrievedChunk:
    return RetrievedChunk(
        node_id=node.node_id,
        repo_id=node.repo_id,
        node_type=node.node_type,
        symbol_name=node.symbol_name,
        qualified_name=node.qualified_name,
        file_path=node.file_path,
        start_line=node.start_line,
        end_line=node.end_line,
        language=node.language,
        docstring=node.docstring,
        code_text=node.code_text,
        enriched_text=node.enriched_text,
        score=score,
        sources=[source],
    )


def _effective_node_types(filters: SearchFilters | None) -> list[str] | None:
    if filters is None:
        return None
    if filters.node_types:
        if filters.exclude_commits:
            return [t for t in filters.node_types if t != NodeType.COMMIT.value]
        return list(filters.node_types)
    if filters.exclude_commits:
        return [
            NodeType.MODULE.value,
            NodeType.CLASS.value,
            NodeType.FUNCTION.value,
            NodeType.METHOD.value,
        ]
    return None


def _matches_filters(node: CodeNode, filters: SearchFilters | None) -> bool:
    if filters is None:
        return True
    if filters.exclude_commits and node.node_type == NodeType.COMMIT:
        return False
    if filters.node_types and node.node_type.value not in filters.node_types:
        return False
    if filters.languages and node.language.lower() not in {
        language.lower() for language in filters.languages
    }:
        return False
    if filters.file_prefix and not node.file_path.startswith(filters.file_prefix):
        return False
    return True


def _build_explanations(
    chunk: RetrievedChunk,
    channel_ranks: dict[str, dict[str, tuple[int, float]]],
    target_symbols: list[str],
    blast_radius: dict[str, Any] | None = None,
) -> list[str]:
    reasons: list[str] = []
    nid = chunk.node_id

    if any(t.lower() == chunk.symbol_name.lower() or chunk.qualified_name.lower().endswith(f".{t.lower()}") for t in target_symbols):
        reasons.append(f"Matches queried symbol '{chunk.symbol_name}'")
    if "exact_symbol" in channel_ranks and nid in channel_ranks["exact_symbol"]:
        rank, _ = channel_ranks["exact_symbol"][nid]
        reasons.append(f"Exact symbol lookup (#{rank})")
    if "bm25" in channel_ranks and nid in channel_ranks["bm25"]:
        rank, score = channel_ranks["bm25"][nid]
        reasons.append(f"BM25 lexical match (#{rank}, score={score:.2f})")
    if "dense" in channel_ranks and nid in channel_ranks["dense"]:
        rank, score = channel_ranks["dense"][nid]
        reasons.append(f"Dense semantic match (#{rank}, cosine={score:.2f})")
    if "temporal" in channel_ranks and nid in channel_ranks["temporal"]:
        rank, _ = channel_ranks["temporal"][nid]
        reasons.append(f"Git commit history match (#{rank})")
    if len(chunk.sources) >= 2:
        reasons.append(f"Multi-channel consensus ({', '.join(chunk.sources)})")

    blast_root = blast_radius.get("symbol_name") if blast_radius and blast_radius.get("found") else None
    if blast_radius and blast_radius.get("found"):
        up_match = next((u for u in blast_radius.get("upstream_callers", []) if u.get("node_id") == nid), None)
        down_match = next((d for d in blast_radius.get("downstream_callees", []) if d.get("node_id") == nid), None)
        sub_match = next((s for s in blast_radius.get("subclasses", []) if s.get("node_id") == nid), None)
        if up_match:
            conf_note = " [uncertain/ambiguous]" if up_match.get("confidence") != "resolved" else ""
            reasons.append(f"Upstream caller of {blast_root} ({up_match.get('distance', 1)}-hop{conf_note})")
        if down_match:
            conf_note = " [uncertain/ambiguous]" if down_match.get("confidence") != "resolved" else ""
            reasons.append(f"Downstream callee of {blast_root} ({down_match.get('distance', 1)}-hop{conf_note})")
        if sub_match:
            reasons.append(f"Subclass of {blast_root} ({sub_match.get('distance', 1)}-hop INHERITS)")
    if "graph_1hop" in chunk.sources and not any("caller of" in r or "callee of" in r or "Subclass of" in r for r in reasons):
        reasons.append("1-hop CALLS/INHERITS/MODIFIED_BY graph neighbor of top seed")

    if chunk.recent_commits:
        rc = chunk.recent_commits[0]
        reasons.append(f"Modified in commit {rc['short_hash']} ({rc.get('message', '')[:60]})")
    if chunk.resolution_status in ("ambiguous", "ambiguous_and_unresolved"):
        reasons.append("Graph links include uncertain/ambiguous dynamic calls")
    elif chunk.resolution_status == "partial_unresolved":
        reasons.append("Contains unresolved dynamic call references")
    if not reasons:
        reasons.append(f"Retrieved via {', '.join(chunk.sources)} (RRF={chunk.score:.4f})")
    return reasons


class HybridRetriever:
    """Orchestrates parallel Dense+BM25 retrieval, RRF, graph expansion, and reranking."""

    def __init__(
        self,
        store: BaseHybridStore,
        graph_store: CodeGraphStore,
        embedder: TextEmbedder,
        reranker: BaseReranker,
        settings: Settings,
    ) -> None:
        self.store = store
        self.graph_store = graph_store
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings

    async def retrieve_candidates(
        self,
        query: str,
        repo_id: str = "default",
        category: QueryCategory | None = None,
        enable_bm25: bool = True,
        enable_graph: bool = True,
        filters: SearchFilters | None = None,
        tracer: StageTraceRecorder | None = None,
    ) -> RetrievalResult:
        t_start = time.perf_counter()
        latencies: dict[str, float] = {}
        trace = tracer or StageTraceRecorder()

        with trace.stage("classify", repo_id=repo_id) as attrs:
            cat = category or classify_query(query)
            target_symbols = extract_target_symbols(query)
            attrs["category"] = cat.value
            attrs["num_targets"] = len(target_symbols)

        node_types = _effective_node_types(filters)
        languages = filters.languages if filters and filters.languages else None
        file_prefix = filters.file_prefix if filters and filters.file_prefix else None

        # 1. Embed query + run parallel searches
        with trace.stage("embed_query", repo_id=repo_id):
            t_emb = time.perf_counter()
            query_vec = await asyncio.to_thread(self.embedder.embed_text, query)
            latencies["embed_ms"] = round((time.perf_counter() - t_emb) * 1000.0, 2)

        with trace.stage("parallel_search", repo_id=repo_id) as search_attrs:
            t0 = time.perf_counter()
            tasks: dict[str, Any] = {
                "dense": asyncio.to_thread(
                    self.store.search_dense,
                    query_vec,
                    self.settings.dense_top_k,
                    repo_id,
                    node_types,
                    languages,
                    file_prefix,
                )
            }
            if enable_bm25:
                tasks["bm25"] = asyncio.to_thread(
                    self.store.search_bm25,
                    query,
                    self.settings.bm25_top_k,
                    repo_id,
                    node_types,
                    languages,
                    file_prefix,
                )
            if target_symbols or cat in (QueryCategory.SYMBOL, QueryCategory.STRUCTURAL):
                tasks["exact_symbol"] = asyncio.to_thread(
                    self.store.search_exact_symbol,
                    " ".join(target_symbols) if target_symbols else query,
                    10,
                    repo_id,
                    node_types,
                    languages,
                    file_prefix,
                )
            if cat == QueryCategory.TEMPORAL and not (filters and filters.exclude_commits):
                tasks["temporal"] = asyncio.to_thread(
                    self.store.search_bm25,
                    query,
                    15,
                    repo_id,
                    [NodeType.COMMIT.value],
                    None,
                    file_prefix,
                )

            keys = list(tasks.keys())
            raw_results = await asyncio.gather(*[tasks[k] for k in keys])
            ranked_lists = dict(zip(keys, raw_results, strict=True))
            latencies["parallel_search_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            search_attrs["channels"] = ",".join(keys)

        channel_ranks: dict[str, dict[str, tuple[int, float]]] = {}
        for ch_name, items in ranked_lists.items():
            channel_ranks[ch_name] = {
                c.node_id: (rank, c.score) for rank, c in enumerate(items, start=1)
            }

        # 2. Reciprocal Rank Fusion
        with trace.stage("rrf_fusion", repo_id=repo_id) as rrf_attrs:
            t1 = time.perf_counter()
            weights = self._category_weights(cat)
            fused = reciprocal_rank_fusion(
                ranked_lists=ranked_lists,
                k=self.settings.rrf_k,
                weights=weights,
            )
            latencies["rrf_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)
            rrf_attrs["fused_count"] = len(fused)

        # 3. Graph 1-hop expansion + Blast radius
        with trace.stage("graph_expand", repo_id=repo_id) as g_attrs:
            t2 = time.perf_counter()
            blast_radius: dict[str, Any] = {}
            candidates = list(fused[: self.settings.rerank_candidates])
            candidate_ids = {c.node_id for c in candidates}

            if enable_graph and fused:
                seed_nodes = fused[:5]
                expansion_ids: list[str] = []
                for seed in seed_nodes:
                    for nb_id in self.graph_store.get_1hop_expansion_ids(seed.node_id, max_neighbors=4):
                        if nb_id not in candidate_ids and nb_id not in expansion_ids:
                            expansion_ids.append(nb_id)

                if cat == QueryCategory.STRUCTURAL:
                    root_target = target_symbols[0] if target_symbols else seed_nodes[0].node_id
                    blast_radius = self.graph_store.get_blast_radius(
                        root_target, hops=2, repo_id=repo_id
                    )
                    if blast_radius.get("found"):
                        for item in (
                            blast_radius.get("upstream_callers", [])[:4]
                            + blast_radius.get("downstream_callees", [])[:4]
                        ):
                            nid = item["node_id"]
                            if nid not in candidate_ids and nid not in expansion_ids:
                                expansion_ids.append(nid)

                if expansion_ids:
                    fetched_nodes = await asyncio.to_thread(
                        self.store.get_nodes_by_ids,
                        expansion_ids[:16],
                        repo_id,
                    )
                    base_score = fused[min(4, len(fused) - 1)].score * 0.85
                    for node in fetched_nodes:
                        if node.node_id not in candidate_ids and _matches_filters(node, filters):
                            candidates.append(_node_to_chunk(node, base_score, "graph_1hop"))
                            candidate_ids.add(node.node_id)

            for chunk in candidates:
                chunk.graph_neighbors = self.graph_store.get_1hop_expansion_ids(
                    chunk.node_id, max_neighbors=4
                )
                chunk.recent_commits = self.graph_store.get_recent_commits(
                    chunk.node_id, limit=3, repo_id=repo_id
                )
                links = self.graph_store.get_node_links(chunk.node_id)
                chunk.graph_links = links[:10]
                if links:
                    ambig = sum(1 for link in links if link.get("confidence") == "ambiguous")
                    unres = sum(1 for link in links if link.get("confidence") == "unresolved")
                    if unres > 0 and ambig > 0:
                        chunk.resolution_status = "ambiguous_and_unresolved"
                    elif ambig > 0:
                        chunk.resolution_status = "ambiguous"
                    elif unres > 0:
                        chunk.resolution_status = "partial_unresolved"
                    else:
                        chunk.resolution_status = "resolved"
                    chunk.confidence = round(
                        sum(float(link.get("weight", 1.0)) for link in links) / len(links), 3
                    )
                chunk.why_matched = _build_explanations(
                    chunk, channel_ranks, target_symbols, blast_radius=blast_radius
                )

            candidates = candidates[: self.settings.rerank_candidates]
            latencies["graph_expand_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)
            g_attrs["candidates"] = len(candidates)

        latencies["total_retrieval_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)

        return RetrievalResult(
            category=cat,
            target_symbols=target_symbols,
            candidates=candidates,
            top_chunks=candidates[: self.settings.final_top_k],
            blast_radius=blast_radius,
            should_abstain=False,
            stage_latencies_ms=latencies,
            trace_id=trace.trace_id,
        )

    async def retrieve_and_rerank(
        self,
        query: str,
        repo_id: str = "default",
        enable_bm25: bool = True,
        enable_graph: bool = True,
        enable_reranker: bool = True,
        filters: SearchFilters | None = None,
        tracer: StageTraceRecorder | None = None,
    ) -> RetrievalResult:
        trace = tracer or StageTraceRecorder()
        res = await self.retrieve_candidates(
            query=query,
            repo_id=repo_id,
            enable_bm25=enable_bm25,
            enable_graph=enable_graph,
            filters=filters,
            tracer=trace,
        )
        with trace.stage("rerank", repo_id=repo_id):
            t0 = time.perf_counter()
            if enable_reranker and res.candidates:
                res.top_chunks = await asyncio.to_thread(
                    self.reranker.rerank,
                    query,
                    res.candidates,
                    self.settings.final_top_k,
                    self.settings.max_context_tokens,
                    res.category,
                    res.blast_radius,
                )
            else:
                res.top_chunks = res.candidates[: self.settings.final_top_k]
            res.stage_latencies_ms["rerank_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        with trace.stage("abstention_check", repo_id=repo_id) as abst_attrs:
            res.should_abstain = self._check_abstention(query, res.top_chunks, res.target_symbols)
            abst_attrs["abstained"] = res.should_abstain
        return res

    @staticmethod
    def _category_weights(category: QueryCategory) -> dict[str, float]:
        if category == QueryCategory.SYMBOL:
            return {"exact_symbol": 1.6, "bm25": 1.2, "dense": 0.8}
        if category == QueryCategory.STRUCTURAL:
            return {"exact_symbol": 1.4, "bm25": 1.1, "dense": 1.0}
        if category == QueryCategory.TEMPORAL:
            return {"temporal": 1.5, "bm25": 1.2, "dense": 1.0, "exact_symbol": 1.1}
        return {"dense": 1.1, "bm25": 1.0, "exact_symbol": 0.9}

    @staticmethod
    def _check_abstention(
        query: str,
        top_chunks: list[RetrievedChunk],
        target_symbols: list[str],
    ) -> bool:
        if not top_chunks:
            return True

        corpus_text = " ".join(
            (c.enriched_text or c.code_text or "").lower() + " " + c.symbol_name.lower()
            for c in top_chunks
        )
        corpus_tokens = set(tokenize_code(corpus_text))

        explicit_idents = [m.lower() for m in SNAKE_CAMEL_IDENT.findall(query)]
        if explicit_idents:
            if not any(ident in corpus_text for ident in explicit_idents):
                return True

        q_tokens = [t for t in tokenize_code(query) if t not in STOPWORDS and len(t) >= 3]
        if not q_tokens:
            return False

        matched = sum(1 for t in q_tokens if t in corpus_tokens)
        overlap_ratio = matched / len(q_tokens)
        best_dense_only = max((c.score for c in top_chunks), default=0.0)

        if overlap_ratio < 0.25 and best_dense_only < 0.35:
            return True
        if matched == 0:
            return True
        return False
