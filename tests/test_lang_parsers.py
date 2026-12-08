"""Tests for multi-language extractors (TypeScript/JavaScript, Go, Java, Rust) and citations."""

from pathlib import Path

from devgraph.embeddings.embedder import LocalHashEmbedder
from devgraph.ingestion.ast_parser import resolve_repository_edges
from devgraph.ingestion.lang_parsers import MultiLanguageExtractor
from devgraph.ingestion.pipeline import IngestionPipeline
from devgraph.models import EdgeType, NodeType, RetrievedChunk
from devgraph.retrieval.citations import verify_citations
from devgraph.storage.graph_store import CodeGraphStore
from devgraph.storage.sqlite_store import SQLiteHybridStore


def test_typescript_and_javascript_extraction_and_edges() -> None:
    ext = MultiLanguageExtractor()
    ts_jwt = b"""/** Verifies JWT tokens. */
export class TokenService {
    parseToken(token: string): boolean {
        return this.checkSignature(token);
    }

    checkSignature(token: string): boolean {
        return token.length > 10;
    }
}
"""
    ts_auth = b"""import { TokenService } from './jwt';

export async function verifyUser(service: TokenService, hdr: string): Promise<boolean> {
    return service.parseToken(hdr);
}
"""
    pf_jwt = ext.parse_source(ts_jwt, "src/auth/jwt.ts", repo_id="ts_repo")
    pf_auth = ext.parse_source(ts_auth, "src/auth/handler.ts", repo_id="ts_repo")

    assert pf_jwt.language == "typescript"
    syms = {n.symbol_name: n for n in pf_jwt.nodes + pf_auth.nodes}
    assert syms["TokenService"].node_type == NodeType.CLASS
    assert syms["parseToken"].node_type == NodeType.METHOD
    assert syms["parseToken"].parent_symbol == "TokenService"
    assert syms["verifyUser"].node_type == NodeType.FUNCTION
    assert syms["verifyUser"].metadata.get("var_types", {}).get("service") == "TokenService"

    edges = resolve_repository_edges([pf_jwt, pf_auth])
    edge_set = {(e.source_id, e.target_id, e.edge_type, e.confidence) for e in edges}
    assert (
        "ts_repo::mod:src/auth/handler.ts",
        "ts_repo::mod:src/auth/jwt.ts",
        EdgeType.IMPORTS,
        "resolved",
    ) in edge_set
    assert (
        "ts_repo::fn:src/auth/handler.ts:verifyUser",
        "ts_repo::meth:src/auth/jwt.ts:TokenService.parseToken",
        EdgeType.CALLS,
        "resolved",
    ) in edge_set
    assert (
        "ts_repo::meth:src/auth/jwt.ts:TokenService.parseToken",
        "ts_repo::meth:src/auth/jwt.ts:TokenService.checkSignature",
        EdgeType.CALLS,
        "resolved",
    ) in edge_set


def test_go_java_rust_extraction() -> None:
    ext = MultiLanguageExtractor()

    go_src = b"""package auth

// Limiter checks request quotas.
type Limiter struct {
    maxReq int
}

// Allow verifies if client is under limit.
func (l *Limiter) Allow(client string) bool {
    return l.checkWindow(client)
}

func (l *Limiter) checkWindow(client string) bool {
    return true
}
"""
    java_src = b"""package com.acme.billing;

/** Calculates invoice totals. */
public class InvoiceService extends BaseService {
    public int calculateTotal(int cents) {
        return applyTax(cents);
    }

    private int applyTax(int cents) {
        return cents;
    }
}
"""
    rust_src = b"""/// Handles storage operations.
pub struct Ledger {
    count: usize,
}

impl Ledger {
    pub fn record_entry(&mut self, amount: u64) -> bool {
        self.validate(amount)
    }

    fn validate(&self, amount: u64) -> bool {
        amount > 0
    }
}
"""
    pf_go = ext.parse_source(go_src, "internal/auth/limiter.go", repo_id="poly")
    pf_java = ext.parse_source(java_src, "src/com/acme/billing/InvoiceService.java", repo_id="poly")
    pf_rs = ext.parse_source(rust_src, "src/ledger.rs", repo_id="poly")

    go_names = {n.symbol_name: n for n in pf_go.nodes}
    assert go_names["Limiter"].node_type == NodeType.CLASS
    assert go_names["Allow"].node_type == NodeType.METHOD
    assert go_names["Allow"].parent_symbol == "Limiter"
    assert "self.checkWindow" in go_names["Allow"].calls

    java_names = {n.symbol_name: n for n in pf_java.nodes}
    assert java_names["InvoiceService"].bases == ["BaseService"]
    assert java_names["InvoiceService"].docstring == "Calculates invoice totals."
    assert java_names["calculateTotal"].node_type == NodeType.METHOD

    rs_names = {n.symbol_name: n for n in pf_rs.nodes}
    assert rs_names["Ledger"].node_type == NodeType.CLASS
    assert rs_names["record_entry"].node_type == NodeType.METHOD
    assert rs_names["record_entry"].parent_symbol == "Ledger"


def test_multilang_pipeline_ingestion_and_citation_verification(tmp_path: Path) -> None:
    repo = tmp_path / "poly_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.ts").write_text(
        "export function greetUser(name: string): string { return name; }\n",
        encoding="utf-8",
    )
    (repo / "src" / "main.go").write_text(
        "package main\nfunc RunServer() int { return 200 }\n",
        encoding="utf-8",
    )
    (repo / "src" / "helper.py").write_text(
        "def py_helper() -> int:\n    return 1\n",
        encoding="utf-8",
    )

    store = SQLiteHybridStore(tmp_path / "poly.db")
    graph_store = CodeGraphStore(tmp_path / "poly_graph.json")
    pipeline = IngestionPipeline(store, graph_store, LocalHashEmbedder(384))
    stats = pipeline.ingest_repository(repo, repo_id="poly")
    assert stats.files_scanned == 3
    db_stats = store.get_stats(repo_id="poly")
    assert set(db_stats["nodes_by_language"].keys()) == {"typescript", "go", "python"}

    # Verify non-Python citations work in citations.py
    chunks = [
        RetrievedChunk(
            node_id="poly::fn:src/app.ts:greetUser",
            repo_id="poly",
            node_type=NodeType.FUNCTION,
            symbol_name="greetUser",
            file_path="src/app.ts",
            start_line=1,
            end_line=1,
            language="typescript",
            code_text="export function greetUser(name: string): string { return name; }",
        ),
        RetrievedChunk(
            node_id="poly::fn:src/main.go:RunServer",
            repo_id="poly",
            node_type=NodeType.FUNCTION,
            symbol_name="RunServer",
            file_path="src/main.go",
            start_line=2,
            end_line=2,
            language="go",
            code_text="func RunServer() int { return 200 }",
        ),
    ]
    cites, ok = verify_citations("See [src/app.ts:1-1] and [src/main.go:2-2].", chunks)
    assert ok is True
    assert len(cites) == 2
    store.close()
