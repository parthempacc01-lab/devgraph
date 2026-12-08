"""Tests for multi-repository isolation and graph resolution confidence."""

from pathlib import Path

import pytest

from devgraph.api.deps import create_runtime
from devgraph.config import Settings
from devgraph.ingestion.ast_parser import PythonASTExtractor, resolve_repository_edges
from devgraph.models import EdgeType


def test_type_annotation_narrowing_and_unresolved_links() -> None:
    extractor = PythonASTExtractor()
    svc_a = b"""
class PaymentGateway:
    def charge(self, amount: int) -> bool:
        return True
"""
    svc_b = b"""
class MockGateway:
    def charge(self, amount: int) -> bool:
        return False
"""
    caller = b"""
from svc_a import PaymentGateway

def execute_payment(gw: PaymentGateway) -> bool:
    gw.charge(100)
    return unknown_dispatcher.send_receipt()
"""
    pfs = [
        extractor.parse_source(svc_a, "svc_a.py", repo_id="r1"),
        extractor.parse_source(svc_b, "svc_b.py", repo_id="r1"),
        extractor.parse_source(caller, "caller.py", repo_id="r1"),
    ]
    edges = resolve_repository_edges(pfs)
    call_edges = [
        e for e in edges if e.edge_type == EdgeType.CALLS and e.source_id == "r1::fn:caller.py:execute_payment"
    ]
    # gw.charge narrowed to PaymentGateway.charge via parameter type annotation!
    resolved_targets = [e for e in call_edges if e.confidence == "resolved"]
    assert len(resolved_targets) == 1
    assert resolved_targets[0].target_id == "r1::meth:svc_a.py:PaymentGateway.charge"
    assert resolved_targets[0].metadata.get("resolution_reason") == "type_annotation"

    # unknown_dispatcher.send_receipt tracked as unresolved link
    unresolved_edges = [e for e in call_edges if e.confidence == "unresolved"]
    assert len(unresolved_edges) == 1
    assert unresolved_edges[0].metadata.get("raw_call") == "unknown_dispatcher.send_receipt"


@pytest.mark.asyncio
async def test_multi_repo_isolation_identical_paths_do_not_collide(tmp_path: Path) -> None:
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    # Identical file paths and symbol names with completely different behavior
    (repo_a / "service.py").write_text(
        'def handle_request(order_id: str) -> str:\n'
        '    """Alpha billing handler."""\n'
        '    return f"alpha_billing:{order_id}"\n\n'
        'def alpha_caller() -> str:\n'
        '    return handle_request("1")\n',
        encoding="utf-8",
    )
    (repo_b / "service.py").write_text(
        'def handle_request(session_id: str) -> str:\n'
        '    """Beta auth handler."""\n'
        '    return f"beta_auth:{session_id}"\n\n'
        'def beta_caller() -> str:\n'
        '    return handle_request("2")\n',
        encoding="utf-8",
    )

    settings = Settings(
        storage_backend="sqlite",
        sqlite_path=tmp_path / "shared.db",
        graph_path=tmp_path / "shared_graph.json",
        embedding_backend="local_hash",
        reranker_backend="heuristic",
        llm_backend="extractive",
    )
    rt = create_runtime(settings)
    try:
        s_a = rt.pipeline.ingest_repository(repo_a, repo_id="alpha")
        s_b = rt.pipeline.ingest_repository(repo_b, repo_id="beta")
        assert s_a.nodes_indexed > 0
        assert s_b.nodes_indexed > 0

        # Both repos coexist in DB and Graph without collision
        nodes_a = rt.store.get_code_nodes(repo_id="alpha")
        nodes_b = rt.store.get_code_nodes(repo_id="beta")
        assert {n.node_id for n in nodes_a}.isdisjoint({n.node_id for n in nodes_b})
        assert any(n.node_id == "alpha::mod:service.py" for n in nodes_a)
        assert any(n.node_id == "beta::mod:service.py" for n in nodes_b)

        # Graph blast radius is strictly isolated per repo_id
        blast_a = rt.graph_store.get_blast_radius("handle_request", hops=2, repo_id="alpha")
        blast_b = rt.graph_store.get_blast_radius("handle_request", hops=2, repo_id="beta")
        assert {c["symbol_name"] for c in blast_a["upstream_callers"]} == {"alpha_caller"}
        assert {c["symbol_name"] for c in blast_b["upstream_callers"]} == {"beta_caller"}

        # Queries against alpha never return beta chunks, and vice versa
        resp_a = await rt.agent.aquery("How does handle_request work?", repo_id="alpha")
        resp_b = await rt.agent.aquery("How does handle_request work?", repo_id="beta")
        assert all(c.repo_id == "alpha" for c in resp_a.retrieved_chunks)
        assert all(c.repo_id == "beta" for c in resp_b.retrieved_chunks)
        assert "alpha_billing" in resp_a.retrieved_chunks[0].code_text or any(
            "alpha_billing" in c.code_text for c in resp_a.retrieved_chunks
        )
        assert any("beta_auth" in c.code_text for c in resp_b.retrieved_chunks)

        # Deleting a file in alpha does NOT affect beta
        rt.store.delete_files(["service.py"], repo_id="alpha")
        assert rt.store.get_code_nodes(repo_id="alpha") == []
        assert len(rt.store.get_code_nodes(repo_id="beta")) > 0
    finally:
        rt.close()
