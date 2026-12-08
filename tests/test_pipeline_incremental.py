"""Tests for incremental SHA-256 re-indexing (add, unchanged, update, delete)."""

from pathlib import Path

from devgraph.embeddings.embedder import LocalHashEmbedder
from devgraph.ingestion.pipeline import IngestionPipeline
from devgraph.storage.graph_store import CodeGraphStore
from devgraph.storage.sqlite_store import SQLiteHybridStore


def test_incremental_ingestion_skips_unchanged_and_handles_updates_deletes(tmp_path: Path) -> None:
    repo = tmp_path / "sample"
    repo.mkdir()
    f1 = repo / "alpha.py"
    f2 = repo / "beta.py"
    f1.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    f2.write_text("def farewell():\n    return 'bye'\n", encoding="utf-8")

    store = SQLiteHybridStore(tmp_path / "db.sqlite")
    graph_store = CodeGraphStore(tmp_path / "graph.json")
    embedder = LocalHashEmbedder(dim=384)
    pipeline = IngestionPipeline(store=store, graph_store=graph_store, embedder=embedder)

    # 1. Initial ingest
    s1 = pipeline.ingest_repository(repo, repo_id="test")
    assert s1.files_scanned == 2
    assert s1.files_added == 2
    assert s1.files_unchanged == 0
    assert s1.nodes_indexed > 0

    # 2. Re-ingest with no changes -> 0 files parsed/re-embedded
    s2 = pipeline.ingest_repository(repo, repo_id="test")
    assert s2.files_added == 0
    assert s2.files_updated == 0
    assert s2.files_deleted == 0
    assert s2.files_unchanged == 2
    assert s2.nodes_indexed == 0

    # 3. Modify alpha.py, delete beta.py, add gamma.py
    f1.write_text("def greet(name: str):\n    return f'hi {name}'\n", encoding="utf-8")
    f2.unlink()
    (repo / "gamma.py").write_text("def added_fn():\n    return 42\n", encoding="utf-8")

    s3 = pipeline.ingest_repository(repo, repo_id="test")
    assert s3.files_added == 1
    assert s3.files_updated == 1
    assert s3.files_deleted == 1
    assert s3.files_unchanged == 0

    nodes = store.get_code_nodes(repo_id="test")
    files_in_store = {n.file_path for n in nodes}
    assert "alpha.py" in files_in_store
    assert "gamma.py" in files_in_store
    assert "beta.py" not in files_in_store
    store.close()
