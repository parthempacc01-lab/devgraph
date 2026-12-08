"""Tests for API security controls (auth, RBAC, path allowlist, size limit, rate limit) and UX endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from devgraph.api.app import create_app
from devgraph.config import Settings
from eval.sample_repo import materialize_benchmark_repo


def test_api_security_auth_rbac_path_size_and_rate_limit(tmp_path: Path) -> None:
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    repo_dir = materialize_benchmark_repo(allowed_root / "demo_repo")

    settings = Settings(
        storage_backend="sqlite",
        sqlite_path=tmp_path / "sec.db",
        graph_path=tmp_path / "sec_graph.json",
        auth_enabled=True,
        api_keys="adm_tok:admin,read_tok:reader",
        allowed_repo_roots=[allowed_root],
        max_request_bytes=4096,
        rate_limit_requests=20,
        rate_limit_window_seconds=60,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # Web UI and liveness/readiness probes are accessible without auth
        assert client.get("/").status_code == 200
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200

        # Protected endpoints reject missing or wrong credentials (401)
        assert client.get("/repos").status_code == 401
        assert client.get("/repos", headers={"X-API-Key": "wrong"}).status_code == 401

        # Reader token cannot register or ingest (403 RBAC)
        r_forbid = client.post(
            "/repos",
            headers={"Authorization": "Bearer read_tok"},
            json={"repo_id": "demo", "repo_path": str(repo_dir)},
        )
        assert r_forbid.status_code == 403

        # Admin token cannot ingest path outside allowed_repo_roots (403)
        r_escape = client.post(
            "/repos",
            headers={"X-API-Key": "adm_tok"},
            json={"repo_id": "escape", "repo_path": str(outside_dir)},
        )
        assert r_escape.status_code == 403

        # Invalid repo_id rejected (400)
        r_bad_id = client.post(
            "/repos",
            headers={"X-API-Key": "adm_tok"},
            json={"repo_id": "../evil", "repo_path": str(repo_dir)},
        )
        assert r_bad_id.status_code == 400

        # Request exceeding max_request_bytes rejected (413)
        oversized = {"query": "x" * 5000, "repo_id": "demo"}
        r_big = client.post("/query", headers={"X-API-Key": "read_tok"}, json=oversized)
        assert r_big.status_code == 413

        # Valid registration + ingestion + filtered query + SSE streaming + graph visualization
        assert (
            client.post(
                "/repos",
                headers={"X-API-Key": "adm_tok"},
                json={"repo_id": "demo", "repo_path": str(repo_dir)},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/ingest",
                headers={"X-API-Key": "adm_tok"},
                json={"repo_id": "demo"},
            ).status_code
            == 200
        )

        # Search filters
        r_filt = client.post(
            "/query",
            headers={"X-API-Key": "read_tok"},
            json={
                "query": "Where is parse_token defined?",
                "repo_id": "demo",
                "filters": {"languages": ["python"], "file_prefix": "auth/"},
            },
        )
        assert r_filt.status_code == 200
        chunks = r_filt.json()["retrieved_chunks"]
        assert chunks
        assert all(c["file_path"].startswith("auth/") for c in chunks)

        # SSE streaming endpoint
        with client.stream(
            "POST",
            "/query/stream",
            headers={"X-API-Key": "read_tok"},
            json={"query": "Where is parse_token defined?", "repo_id": "demo"},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            body = "".join(stream_resp.iter_text())
            assert "event: stage" in body
            assert "event: retrieval" in body
            assert "event: token" in body
            assert "event: done" in body

        # Graph visualization endpoint (centered and default 1-2 hop auto-centered)
        r_vis = client.get("/graph/visualize?repo_id=demo&center=parse_token&hops=2", headers={"X-API-Key": "read_tok"})
        assert r_vis.status_code == 200
        vis = r_vis.json()
        assert len(vis["nodes"]) >= 2
        assert len(vis["edges"]) >= 1
        assert vis["resolved_center"]["label"] == "parse_token"
        assert "clusters" in vis and len(vis["clusters"]) >= 1
        assert "available_symbols" in vis and len(vis["available_symbols"]) >= 1
        assert all("hop" in n and "cluster" in n for n in vis["nodes"])

        r_vis_default = client.get("/graph/visualize?repo_id=demo&hops=1", headers={"X-API-Key": "read_tok"})
        assert r_vis_default.status_code == 200
        vis_def = r_vis_default.json()
        assert vis_def["resolved_center"] is not None
        assert all(n["hop"] <= 1 for n in vis_def["nodes"])

        # Benchmarks & value highlights endpoint
        r_bench = client.get("/benchmarks/summary", headers={"X-API-Key": "read_tok"})
        assert r_bench.status_code == 200
        bench_data = r_bench.json()
        assert len(bench_data["highlights"]) == 4

        # UI contains zoom/pan, clustering, saved queries, repo management, and onboarding
        ui_html = client.get("/").text
        assert "Cluster by module" in ui_html
        assert "Save Query" in ui_html
        assert "Quickstart Onboarding" in ui_html
        assert "Why DevGraph vs ChatGPT" in ui_html

        # Delete repo cleanly
        r_del = client.delete("/repos/demo", headers={"X-API-Key": "adm_tok"})
        assert r_del.status_code == 200
        assert client.get("/repos/demo", headers={"X-API-Key": "read_tok"}).status_code == 404


def test_api_rate_limiting_returns_429(tmp_path: Path) -> None:
    settings = Settings(
        storage_backend="sqlite",
        sqlite_path=tmp_path / "rl.db",
        graph_path=tmp_path / "rl_graph.json",
        auth_enabled=False,
        rate_limit_requests=3,
        rate_limit_window_seconds=60,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        for _ in range(3):
            assert client.get("/repos").status_code == 200
        r4 = client.get("/repos")
        assert r4.status_code == 429
        assert "Retry-After" in r4.headers
