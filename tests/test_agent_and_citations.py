"""Tests for LangGraph agent workflow and strict citation verification."""

from pathlib import Path

import pytest

from devgraph.api.deps import create_runtime
from devgraph.config import Settings
from devgraph.models import NodeType, QueryCategory, RetrievedChunk
from devgraph.retrieval.citations import verify_citations
from eval.sample_repo import materialize_benchmark_repo


def test_citation_verifier_flags_valid_and_hallucinated_refs() -> None:
    chunks = [
        RetrievedChunk(
            node_id="meth:auth/jwt.py:TokenManager.parse_token",
            node_type=NodeType.METHOD,
            symbol_name="parse_token",
            file_path="auth/jwt.py",
            start_line=22,
            end_line=35,
            code_text="def parse_token(self): pass",
            recent_commits=[{"short_hash": "a1b2c3d", "commit_hash": "a1b2c3d4e5f6"}],
        )
    ]
    ans_ok = "Token expiry is checked in [auth/jwt.py:22-35] per [commit:a1b2c3d]."
    cites_ok, all_ok = verify_citations(ans_ok, chunks)
    assert all_ok is True
    assert len(cites_ok) == 2

    ans_bad = "Checked [auth/jwt.py:22-35] and [billing/fake.py:1-10] and [commit:deadbeef]."
    cites_bad, all_bad = verify_citations(ans_bad, chunks)
    assert all_bad is False
    assert cites_bad[0].verified is True
    assert cites_bad[1].verified is False
    assert cites_bad[2].verified is False


@pytest.mark.asyncio
async def test_langgraph_agent_grounded_answer_and_abstention(tmp_path: Path) -> None:
    repo_dir = materialize_benchmark_repo(tmp_path / "repo")
    settings = Settings(
        storage_backend="sqlite",
        sqlite_path=tmp_path / "devgraph.db",
        graph_path=tmp_path / "graph.json",
        embedding_backend="local_hash",
        reranker_backend="heuristic",
        llm_backend="extractive",
    )
    rt = create_runtime(settings)
    try:
        rt.pipeline.ingest_repository(repo_dir, repo_id="default")

        # Answerable temporal query
        resp = await rt.agent.aquery("Why was parse_token modified recently?", repo_id="default")
        assert resp.category == QueryCategory.TEMPORAL
        assert resp.abstained is False
        assert resp.all_citations_verified is True
        assert len(resp.citations) >= 1

        # Unanswerable query -> abstains
        unans = await rt.agent.aquery(
            "How does verify_stripe_webhook validate Stripe signatures?",
            repo_id="default",
        )
        assert unans.abstained is True
    finally:
        rt.close()
