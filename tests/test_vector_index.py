"""Tests for SQLite IVF-Flat ANN vector index accuracy, filtering, deletion, and persistence."""

from pathlib import Path

import numpy as np

from devgraph.models import CodeNode, NodeType, make_node_id
from devgraph.storage.sqlite_store import SQLiteHybridStore


def test_ivf_vector_index_recall_filters_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "vec.db"
    rng = np.random.default_rng(7)
    dim = 64
    n = 700  # Exceeds EXACT_THRESHOLD (512) to exercise IVF clustering

    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    nodes = [
        CodeNode(
            node_id=make_node_id("rvec", "fn", f"f{i % 10}.py", f"fn_{i}"),
            repo_id="rvec",
            node_type=NodeType.FUNCTION if i % 2 == 0 else NodeType.METHOD,
            symbol_name=f"fn_{i}",
            qualified_name=f"f{i % 10}.fn_{i}",
            file_path=f"{'auth' if i % 3 == 0 else 'billing'}/f{i % 10}.py",
            start_line=1,
            end_line=5,
            code_text=f"def fn_{i}(): pass",
            enriched_text=f"def fn_{i}(): pass",
            language="python" if i % 2 == 0 else "typescript",
        )
        for i in range(n)
    ]

    store = SQLiteHybridStore(db_path=db_path, embedding_dim=dim)
    store.upsert_nodes(nodes, vecs.tolist())

    idx = store.vector_index.get_or_create("rvec")
    assert idx.centroids is not None
    assert len(idx.centroids) >= 8

    # Check ANN recall@10 vs brute force on 10 queries (random isotropic 64D vectors)
    recalls = []
    for q_idx in range(0, 100, 10):
        q = vecs[q_idx].tolist()
        ann_res = store.search_dense(q, top_k=10, repo_id="rvec")
        assert ann_res[0].node_id == nodes[q_idx].node_id
        ann_hits = {c.node_id for c in ann_res}
        exact_hits = {c.node_id for c in store.search_dense_bruteforce(q, top_k=10, repo_id="rvec")}
        recalls.append(len(ann_hits & exact_hits) / 10.0)
    assert sum(recalls) / len(recalls) >= 0.85

    # Check language and file_prefix filters
    ts_auth = store.search_dense(
        vecs[0].tolist(),
        top_k=10,
        repo_id="rvec",
        languages=["typescript"],
        file_prefix="auth/",
    )
    assert len(ts_auth) > 0
    assert all(c.language == "typescript" and c.file_path.startswith("auth/") for c in ts_auth)

    # Close and reopen: index loads from disk sidecar cleanly
    store.close()
    reopened = SQLiteHybridStore(db_path=db_path, embedding_dim=dim)
    hits_after_reload = reopened.search_dense(vecs[0].tolist(), top_k=5, repo_id="rvec")
    assert hits_after_reload[0].node_id == nodes[0].node_id

    # Delete a file and verify deleted nodes no longer appear
    reopened.delete_files(["auth/f0.py"], repo_id="rvec")
    hits_after_del = reopened.search_dense(vecs[0].tolist(), top_k=10, repo_id="rvec")
    assert all(c.file_path != "auth/f0.py" for c in hits_after_del)
    reopened.close()
