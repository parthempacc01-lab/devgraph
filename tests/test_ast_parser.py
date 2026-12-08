"""Tests for Tree-sitter Python AST extraction and symbol/call-graph resolution."""

from devgraph.ingestion.ast_parser import PythonASTExtractor, resolve_repository_edges
from devgraph.models import EdgeType, NodeType


def test_ast_extracts_classes_methods_imports_and_calls() -> None:
    extractor = PythonASTExtractor()
    auth_src = b'''"""JWT module."""
import hashlib as hl
from auth.errors import ExpiredTokenError as ExpErr

class TokenManager:
    """Handles tokens."""

    def parse_token(self, token: str) -> dict:
        """Validate token."""
        return self._verify_sig(token)

    def _verify_sig(self, token: str) -> dict:
        hl.sha256(token.encode())
        return {"ok": True}

def verify_user(manager: TokenManager, tok: str) -> dict:
    return manager.parse_token(tok)
'''
    err_src = b'''class AuthError(Exception):
    pass

class ExpiredTokenError(AuthError):
    pass
'''
    pf_auth = extractor.parse_source(auth_src, rel_path="auth/jwt.py")
    pf_err = extractor.parse_source(err_src, rel_path="auth/errors.py")

    assert pf_auth.import_map["hl"] == "hashlib"
    assert pf_auth.import_map["ExpErr"] == "auth.errors.ExpiredTokenError"

    names = {n.symbol_name: n for n in pf_auth.nodes}
    assert names["TokenManager"].node_type == NodeType.CLASS
    assert names["TokenManager"].docstring == "Handles tokens."
    assert names["parse_token"].node_type == NodeType.METHOD
    assert names["parse_token"].parent_symbol == "TokenManager"
    assert names["verify_user"].node_type == NodeType.FUNCTION

    edges = resolve_repository_edges([pf_auth, pf_err])
    edge_tuples = {(e.source_id, e.target_id, e.edge_type, e.confidence) for e in edges}

    # self._verify_sig resolved inside TokenManager
    assert (
        "default::fn:auth/jwt.py:TokenManager.parse_token" in [n.node_id for n in pf_auth.nodes]
        or "default::meth:auth/jwt.py:TokenManager.parse_token" in [n.node_id for n in pf_auth.nodes]
    )
    assert (
        "default::meth:auth/jwt.py:TokenManager.parse_token",
        "default::meth:auth/jwt.py:TokenManager._verify_sig",
        EdgeType.CALLS,
        "resolved",
    ) in edge_tuples

    # Inheritance edge ExpiredTokenError -> AuthError
    assert (
        "default::cls:auth/errors.py:ExpiredTokenError",
        "default::cls:auth/errors.py:AuthError",
        EdgeType.INHERITS,
        "resolved",
    ) in edge_tuples

    # Module import edge auth/jwt.py -> auth/errors.py
    assert (
        "default::mod:auth/jwt.py",
        "default::mod:auth/errors.py",
        EdgeType.IMPORTS,
        "resolved",
    ) in edge_tuples


def test_ambiguous_calls_are_labeled_not_invented_as_certain() -> None:
    extractor = PythonASTExtractor()
    a_src = b"def process():\n    return 1\n"
    b_src = b"def process():\n    return 2\n"
    c_src = b"def run(handler):\n    return handler.process()\n"

    pfs = [
        extractor.parse_source(a_src, "a.py"),
        extractor.parse_source(b_src, "b.py"),
        extractor.parse_source(c_src, "c.py"),
    ]
    edges = resolve_repository_edges(pfs)
    call_edges = [
        e
        for e in edges
        if e.edge_type == EdgeType.CALLS and e.source_id == "default::fn:c.py:run"
    ]
    assert len(call_edges) == 2
    assert all(e.confidence == "ambiguous" for e in call_edges)
    assert {e.target_id for e in call_edges} == {
        "default::fn:a.py:process",
        "default::fn:b.py:process",
    }
    assert all(e.metadata.get("candidate_count") == 2 for e in call_edges)
    assert all(e.metadata.get("uncertain") is True for e in call_edges)


def test_advanced_imports_aliases_inheritance_annotations_and_dynamic_calls() -> None:
    extractor = PythonASTExtractor()

    pkg_init = b"""from .helpers import HelperService
"""
    helpers_src = b"""class BaseRepo:
    def persist(self, item: str) -> bool:
        return True

class HelperService(BaseRepo):
    def format_item(self, item: str) -> str:
        return item.strip()

def compute_score(x: int) -> int:
    return x * 2

def make_service() -> HelperService:
    return HelperService()
"""
    consumer_src = b"""from typing import Optional
import pkg.helpers
from pkg import HelperService as SvcAlias

run_score = pkg.helpers.compute_score

class ChildService(HelperService):
    def __init__(self, repo: Optional[BaseRepo]) -> None:
        self.repo = repo

    def format_item(self, item: str) -> str:
        base_out = super().format_item(item)
        self.persist(base_out)
        self.repo.persist(base_out)
        return base_out

def orchestrate(fn_cb, key: str, handlers: dict) -> None:
    svc = pkg.helpers.make_service()
    svc.format_item("ok")
    run_score(5)
    getattr(svc, "format_item")("dyn")
    handlers[key]()
    fn_cb("cb")
"""

    pfs = [
        extractor.parse_source(pkg_init, "pkg/__init__.py", repo_id="r_adv"),
        extractor.parse_source(helpers_src, "pkg/helpers.py", repo_id="r_adv"),
        extractor.parse_source(consumer_src, "consumer.py", repo_id="r_adv"),
    ]
    edges = resolve_repository_edges(pfs)
    by_src = {}
    for e in edges:
        if e.edge_type == EdgeType.CALLS:
            by_src.setdefault(e.source_id, []).append(e)

    child_fmt_edges = by_src["r_adv::meth:consumer.py:ChildService.format_item"]
    resolved_targets = {e.target_id for e in child_fmt_edges if e.confidence == "resolved"}
    # super().format_item -> HelperService.format_item, self.persist -> BaseRepo.persist, self.repo.persist -> BaseRepo.persist
    assert "r_adv::meth:pkg/helpers.py:HelperService.format_item" in resolved_targets
    assert "r_adv::meth:pkg/helpers.py:BaseRepo.persist" in resolved_targets

    orch_edges = by_src["r_adv::fn:consumer.py:orchestrate"]
    orch_resolved = {e.target_id for e in orch_edges if e.confidence == "resolved"}
    # svc = pkg.helpers.make_service() (import dotted no-alias + return type narrowing -> svc.format_item)
    assert "r_adv::fn:pkg/helpers.py:make_service" in orch_resolved
    assert "r_adv::fn:pkg/helpers.py:compute_score" in orch_resolved
    # svc.format_item resolves to ChildService.format_item or HelperService.format_item
    assert any(t.endswith(":HelperService.format_item") for t in orch_resolved)

    # Dynamic Python calls must be labeled uncertain instead of certain or silently ignored
    uncertain_calls = {
        e.metadata.get("raw_call"): e
        for e in orch_edges
        if e.metadata.get("uncertain") is True
    }
    assert "getattr" in uncertain_calls
    assert uncertain_calls["getattr"].confidence == "unresolved"
    assert "dynamic" in uncertain_calls["getattr"].metadata.get("uncertainty_label", "").lower()

    assert "handlers[key]" in uncertain_calls
    assert uncertain_calls["handlers[key]"].confidence == "unresolved"

    assert "fn_cb" in uncertain_calls
    assert uncertain_calls["fn_cb"].confidence == "unresolved"
