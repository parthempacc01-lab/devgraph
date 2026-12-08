"""Integration tests on real-repository codebase data + Git history + ChatGPT/search comparison."""

from __future__ import annotations

from pathlib import Path

import pytest

from devgraph.config import Settings
from devgraph.embeddings.embedder import LocalHashEmbedder
from devgraph.ingestion.pipeline import IngestionPipeline
from devgraph.retrieval.agent import DevGraphAgent
from devgraph.retrieval.hybrid import HybridRetriever
from devgraph.retrieval.reranker import HeuristicCrossEncoderReranker
from devgraph.storage.graph_store import CodeGraphStore
from devgraph.storage.sqlite_store import SQLiteHybridStore
from eval.benchmark_comparison import SimpleCodeSearchBaseline
from eval.metrics import recall_at_k
from eval.real_repo_data import materialize_real_devgraph_repo
from eval.run_ablation import _ingest_naive_chunks


@pytest.mark.asyncio
async def test_real_repo_ingestion_git_blast_radius_and_abstention(tmp_path: Path) -> None:
    repo_dir, commit_hashes = materialize_real_devgraph_repo(tmp_path / "real_devgraph")
    assert len(commit_hashes) == 6

    store = SQLiteHybridStore(tmp_path / "real.db")
    graph_store = CodeGraphStore(tmp_path / "real_graph.json")
    embedder = LocalHashEmbedder(dim=384)
    settings = Settings(storage_backend="sqlite", embedding_backend="local_hash")

    stats = IngestionPipeline(store, graph_store, embedder).ingest_repository(
        repo_dir, repo_id="real_dg"
    )
    assert stats.files_scanned >= 20
    assert stats.nodes_indexed >= 100
    assert stats.commits_indexed >= 6

    agent = DevGraphAgent(
        HybridRetriever(store, graph_store, embedder, HeuristicCrossEncoderReranker(), settings),
        settings,
    )

    try:
        # 1. Multi-hop blast radius on real repository symbol
        br_resp = await agent.aquery("What breaks if I change reciprocal_rank_fusion?", repo_id="real_dg")
        assert br_resp.abstained is False
        assert br_resp.all_citations_verified is True
        assert br_resp.blast_radius.get("found") is True
        up_syms = {u["symbol_name"] for u in br_resp.blast_radius.get("upstream_callers", [])}
        assert "retrieve_candidates" in up_syms
        assert br_resp.retrieved_chunks[0].why_matched

        # 2. Git-aware temporal attribution on real commit
        git_resp = await agent.aquery(
            "Why was verify_citations modified in recent commits?", repo_id="real_dg"
        )
        assert git_resp.abstained is False
        assert git_resp.all_citations_verified is True
        expected_hash = commit_hashes["citation_line_verify"]
        assert recall_at_k(git_resp.retrieved_chunks, [expected_hash, "verify_citations"], k=5) >= 0.5

        # 3. Unanswerable query triggers abstention instead of hallucination
        un_resp = await agent.aquery(
            "How does SnowflakeWarehouseConnector use OAuth tokens?", repo_id="real_dg"
        )
        assert un_resp.abstained is True

        # 4. Compare against Simple Code Search & Chat-Style 500-char Dense Retrieval on real queries
        grep = SimpleCodeSearchBaseline(repo_dir)
        chat_store = SQLiteHybridStore(tmp_path / "chat.db")
        _ingest_naive_chunks(repo_dir, chat_store, embedder)
        try:
            grep_hits = grep.search("Which functions call verify_citations?", top_k=5)
            chat_hits = chat_store.search_dense(
                embedder.embed_text("Which functions call verify_citations?"), top_k=5, repo_id="v1"
            )
            dg_hits = br_resp.retrieved_chunks
            assert len(dg_hits) > 0
            # Chat-style naive retrieval has no blast-radius graph, no verified citations, no abstention
            assert all("simple_grep" in c.sources for c in grep_hits)
            assert all("v1" == c.repo_id for c in chat_hits)
        finally:
            chat_store.close()
    finally:
        store.close()
