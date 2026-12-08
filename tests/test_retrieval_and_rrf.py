"""Tests for RRF fusion, query router, and hybrid retrieval."""

from pathlib import Path

import pytest

from devgraph.config import Settings
from devgraph.embeddings.embedder import LocalHashEmbedder
from devgraph.ingestion.pipeline import IngestionPipeline
from devgraph.models import NodeType, QueryCategory, RetrievedChunk
from devgraph.retrieval.hybrid import HybridRetriever
from devgraph.retrieval.reranker import HeuristicCrossEncoderReranker, apply_token_budget
from devgraph.retrieval.router import classify_query, extract_target_symbols
from devgraph.retrieval.rrf import reciprocal_rank_fusion
from devgraph.storage.graph_store import CodeGraphStore
from devgraph.storage.sqlite_store import SQLiteHybridStore
from eval.sample_repo import materialize_benchmark_repo


def _make_chunk(nid: str, text: str = "def f(): pass") -> RetrievedChunk:
    return RetrievedChunk(
        node_id=nid,
        node_type=NodeType.FUNCTION,
        symbol_name=nid,
        file_path="mod.py",
        start_line=1,
        end_line=2,
        code_text=text,
        enriched_text=text,
        score=0.5,
        sources=["test"],
    )


def test_rrf_fuses_multiple_lists_and_preserves_sources() -> None:
    d1 = [_make_chunk("a"), _make_chunk("b"), _make_chunk("c")]
    d2 = [_make_chunk("b"), _make_chunk("d"), _make_chunk("a")]
    fused = reciprocal_rank_fusion({"dense": d1, "bm25": d2}, k=60)
    ids = [c.node_id for c in fused]
    # 'a' (rank 1 + 3) and 'b' (rank 2 + 1) lead
    assert set(ids[:2]) == {"a", "b"}
    b_chunk = next(c for c in fused if c.node_id == "b")
    assert "dense" in b_chunk.sources and "bm25" in b_chunk.sources


def test_query_router_classifications() -> None:
    assert classify_query("What breaks if I change parse_token?") == QueryCategory.STRUCTURAL
    assert classify_query("Why was rate-limiting changed recently?") == QueryCategory.TEMPORAL
    assert classify_query("Where is verify_user defined?") == QueryCategory.SYMBOL
    assert classify_query("How does invoice calculation work in billing?") == QueryCategory.CONCEPTUAL
    assert "parse_token" in extract_target_symbols("What breaks if I change `parse_token`?")


def test_token_budget_enforces_limit() -> None:
    big = _make_chunk("big", text="x" * 16000)  # ~4000 tokens
    small = _make_chunk("small", text="def ok(): return 1")
    kept = apply_token_budget([big, small], top_k=5, max_context_tokens=3500)
    assert len(kept) == 1


@pytest.mark.asyncio
async def test_hybrid_retriever_parallel_and_graph_expansion(tmp_path: Path) -> None:
    repo_dir = materialize_benchmark_repo(tmp_path / "repo")
    store = SQLiteHybridStore(tmp_path / "db.sqlite")
    graph_store = CodeGraphStore(tmp_path / "graph.json")
    embedder = LocalHashEmbedder(dim=384)
    settings = Settings(storage_backend="sqlite", embedding_backend="local_hash")

    IngestionPipeline(store, graph_store, embedder).ingest_repository(repo_dir, repo_id="r1")
    retriever = HybridRetriever(
        store=store,
        graph_store=graph_store,
        embedder=embedder,
        reranker=HeuristicCrossEncoderReranker(),
        settings=settings,
    )

    res = await retriever.retrieve_and_rerank("What breaks if I change parse_token?", repo_id="r1")
    assert res.category == QueryCategory.STRUCTURAL
    assert res.should_abstain is False
    assert res.blast_radius.get("found") is True
    assert any(c.symbol_name == "parse_token" for c in res.top_chunks)
    store.close()
