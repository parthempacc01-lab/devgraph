"""Tests for SQLiteHybridStore and CodeGraphStore persistence & traversals."""

from pathlib import Path

from devgraph.embeddings.embedder import LocalHashEmbedder
from devgraph.ingestion.pipeline import IngestionPipeline
from devgraph.storage.graph_store import CodeGraphStore
from devgraph.storage.sqlite_store import SQLiteHybridStore
from eval.sample_repo import materialize_benchmark_repo


def test_graph_blast_radius_commits_and_persistence(tmp_path: Path) -> None:
    repo_dir = materialize_benchmark_repo(tmp_path / "repo")
    db_path = tmp_path / "devgraph.db"
    graph_path = tmp_path / "graph.json"

    store = SQLiteHybridStore(db_path)
    graph_store = CodeGraphStore(graph_path)
    embedder = LocalHashEmbedder(dim=384)

    pipeline = IngestionPipeline(store=store, graph_store=graph_store, embedder=embedder)
    stats = pipeline.ingest_repository(repo_dir, repo_id="test_repo")
    assert stats.nodes_indexed > 15
    assert graph_path.exists()

    # Reload graph from disk deterministically
    reloaded = CodeGraphStore(graph_path)
    blast = reloaded.get_blast_radius("parse_token", hops=2, repo_id="test_repo")
    assert blast["found"] is True
    caller_names = {c["symbol_name"] for c in blast["upstream_callers"]}
    assert "verify_bearer_token" in caller_names
    assert "verify_user" in caller_names

    # Recent commits for parse_token
    commits = reloaded.get_recent_commits(
        "test_repo::meth:auth/jwt.py:TokenManager.parse_token",
        limit=5,
        repo_id="test_repo",
    )
    assert len(commits) >= 1
    assert commits[0]["short_hash"] == "a1b2c3d"

    # Coupling & cycles checks
    coupled = reloaded.get_highly_coupled_modules(top_n=5, repo_id="test_repo")
    assert len(coupled) == 5
    cycles = reloaded.detect_circular_dependencies(repo_id="test_repo")
    assert cycles == []
    store.close()
