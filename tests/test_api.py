"""End-to-end FastAPI endpoint tests using TestClient."""

from pathlib import Path

from fastapi.testclient import TestClient

from devgraph.api.app import create_app
from devgraph.config import Settings
from eval.sample_repo import materialize_benchmark_repo


def test_fastapi_endpoints_end_to_end(tmp_path: Path) -> None:
    repo_dir = materialize_benchmark_repo(tmp_path / "repo")
    settings = Settings(
        storage_backend="sqlite",
        sqlite_path=tmp_path / "api.db",
        graph_path=tmp_path / "api_graph.json",
        embedding_backend="local_hash",
        reranker_backend="heuristic",
        llm_backend="extractive",
        auth_enabled=True,
        api_keys="admin-secret:admin,reader-secret:reader",
        allowed_repo_roots=[tmp_path],
    )
    app = create_app(settings=settings)
    admin_hdr = {"X-API-Key": "admin-secret"}
    reader_hdr = {"X-API-Key": "reader-secret"}

    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200

        r_health = client.get("/health", headers=reader_hdr)
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # Register repository then ingest by repo_id
        r_reg = client.post(
            "/repos",
            headers=admin_hdr,
            json={"repo_id": "default", "repo_path": str(repo_dir), "name": "Sample"},
        )
        assert r_reg.status_code == 200

        r_ingest = client.post(
            "/ingest",
            headers=admin_hdr,
            json={"repo_id": "default"},
        )
        assert r_ingest.status_code == 200
        assert r_ingest.json()["files_added"] == 12

        r_query = client.post(
            "/query",
            headers=reader_hdr,
            json={"query": "What breaks if I change parse_token?", "repo_id": "default"},
        )
        assert r_query.status_code == 200
        qdata = r_query.json()
        assert qdata["category"] == "STRUCTURAL"
        assert qdata["all_citations_verified"] is True
        assert qdata["blast_radius"]["found"] is True
        assert qdata["trace_id"]
        assert qdata["retrieved_chunks"][0]["why_matched"]

        r_blast = client.get("/graph/blast-radius/parse_token?repo_id=default&hops=2", headers=reader_hdr)
        assert r_blast.status_code == 200
        assert r_blast.json()["total_impacted"] >= 2

        r_commits = client.get("/symbols/parse_token/commits?repo_id=default&limit=5", headers=reader_hdr)
        assert r_commits.status_code == 200
        assert r_commits.json()["commits"][0]["short_hash"] == "a1b2c3d"

        r_stats = client.get("/stats?repo_id=default", headers=reader_hdr)
        assert r_stats.status_code == 200
        assert r_stats.json()["indexed_files"] == 12
