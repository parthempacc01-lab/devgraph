"""Core domain schemas shared across ingestion, storage, retrieval, and API."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def make_node_id(repo_id: str, kind: str, *parts: str) -> str:
    """Build a repository-scoped deterministic node identifier."""
    suffix = ":".join(p for p in parts if p)
    return f"{repo_id}::{kind}:{suffix}" if suffix else f"{repo_id}::{kind}"


def strip_repo_scope(node_id: str) -> str:
    """Return the unscoped portion of a node_id (after '{repo_id}::')."""
    if "::" in node_id:
        return node_id.split("::", 1)[1]
    return node_id


def is_external_or_unresolved_id(node_id: str) -> bool:
    """Return True if the node_id represents an external or unresolved placeholder."""
    unscoped = strip_repo_scope(node_id)
    return unscoped.startswith(("ext_mod:", "ext_sym:", "unresolved:"))


class NodeType(str, Enum):
    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    COMMIT = "commit"


class EdgeType(str, Enum):
    CONTAINS = "CONTAINS"
    CALLS = "CALLS"
    IMPORTS = "IMPORTS"
    INHERITS = "INHERITS"
    MODIFIED = "MODIFIED"
    MODIFIED_BY = "MODIFIED_BY"


class QueryCategory(str, Enum):
    SYMBOL = "SYMBOL"
    STRUCTURAL = "STRUCTURAL"
    TEMPORAL = "TEMPORAL"
    CONCEPTUAL = "CONCEPTUAL"


class CodeNode(BaseModel):
    node_id: str
    repo_id: str = "default"
    node_type: NodeType
    symbol_name: str
    qualified_name: str
    file_path: str
    start_line: int
    end_line: int
    parent_symbol: str | None = None
    docstring: str | None = None
    code_text: str
    enriched_text: str = ""
    file_hash: str = ""
    language: str = "python"
    decorators: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    calls: list[str] = Field(default_factory=list)
    bases: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CodeEdge(BaseModel):
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    confidence: str = "resolved"  # "resolved" | "ambiguous" | "external" | "unresolved"
    metadata: dict[str, Any] = Field(default_factory=dict)


class DiffHunk(BaseModel):
    file_path: str
    old_start: int
    old_lines: int
    new_start: int
    new_lines: int
    patch: str = ""


class CommitRecord(BaseModel):
    commit_hash: str
    short_hash: str
    parent_hashes: list[str] = Field(default_factory=list)
    author: str
    timestamp: str
    message: str
    changed_files: list[str] = Field(default_factory=list)
    renames: dict[str, str] = Field(default_factory=dict)
    hunks: list[DiffHunk] = Field(default_factory=list)
    modified_node_ids: list[str] = Field(default_factory=list)


class IngestionStats(BaseModel):
    repo_path: str
    repo_id: str = "default"
    files_scanned: int = 0
    files_added: int = 0
    files_updated: int = 0
    files_deleted: int = 0
    files_unchanged: int = 0
    nodes_indexed: int = 0
    edges_indexed: int = 0
    commits_indexed: int = 0
    duration_ms: float = 0.0


class SearchFilters(BaseModel):
    languages: list[str] | None = None
    node_types: list[str] | None = None
    file_prefix: str | None = None
    exclude_commits: bool = False


class RegisteredRepo(BaseModel):
    repo_id: str
    name: str
    root_path: str
    created_at: str = ""
    last_ingested_at: str | None = None
    status: str = "registered"
    stats: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    node_id: str
    repo_id: str = "default"
    node_type: NodeType
    symbol_name: str
    qualified_name: str = ""
    file_path: str
    start_line: int
    end_line: int
    language: str = "python"
    docstring: str | None = None
    code_text: str
    enriched_text: str = ""
    score: float = 0.0
    rerank_score: float | None = None
    confidence: float = 1.0
    resolution_status: str = "resolved"
    why_matched: list[str] = Field(default_factory=list)
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)
    graph_neighbors: list[str] = Field(default_factory=list)
    graph_links: list[dict[str, Any]] = Field(default_factory=list)
    recent_commits: list[dict[str, Any]] = Field(default_factory=list)


class Citation(BaseModel):
    raw: str
    kind: str  # "code" | "commit"
    target: str
    start_line: int | None = None
    end_line: int | None = None
    verified: bool = False


class QueryResponse(BaseModel):
    query: str
    repo_id: str = "default"
    category: QueryCategory
    answer: str
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)
    all_citations_verified: bool = True
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    blast_radius: dict[str, Any] = Field(default_factory=dict)
    graph_confidence: dict[str, Any] = Field(default_factory=dict)
    unresolved_links: list[dict[str, Any]] = Field(default_factory=list)
    filters: SearchFilters | None = None
    trace_id: str | None = None
    latency_ms: float = 0.0
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
