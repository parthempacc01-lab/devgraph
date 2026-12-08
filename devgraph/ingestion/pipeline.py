"""Incremental repository ingestion pipeline using SHA-256 file hashes."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from devgraph.embeddings.embedder import TextEmbedder
from devgraph.ingestion.ast_parser import (
    ParsedFile,
    compute_sha256,
    resolve_repository_edges,
)
from devgraph.ingestion.enricher import enrich_nodes
from devgraph.ingestion.git_parser import GitHistoryExtractor, map_hunks_to_nodes
from devgraph.ingestion.lang_parsers import MultiLanguageExtractor
from devgraph.models import CodeNode, IngestionStats
from devgraph.storage.base import BaseHybridStore
from devgraph.storage.graph_store import CodeGraphStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Coordinates incremental AST extraction, Git mapping, enrichment, and persistence."""

    def __init__(
        self,
        store: BaseHybridStore,
        graph_store: CodeGraphStore,
        embedder: TextEmbedder,
        git_max_commits: int = 500,
    ) -> None:
        self.store = store
        self.graph_store = graph_store
        self.embedder = embedder
        self.git_max_commits = git_max_commits
        self.ast_extractor = MultiLanguageExtractor()
        self.git_extractor = GitHistoryExtractor()

    def ingest_repository(
        self,
        repo_path: Path,
        repo_id: str = "default",
        force_reindex: bool = False,
    ) -> IngestionStats:
        t0 = time.perf_counter()
        repo_root = Path(repo_path).resolve()
        if not repo_root.exists():
            raise FileNotFoundError(f"Repository path does not exist: {repo_root}")

        py_files = self.ast_extractor.discover_source_files(repo_root)
        existing_hashes = {} if force_reindex else self.store.get_file_hashes(repo_id=repo_id)

        current_hashes: dict[str, str] = {}
        current_bytes: dict[str, bytes] = {}
        for fpath in py_files:
            rel_path = fpath.relative_to(repo_root).as_posix()
            raw = fpath.read_bytes()
            current_bytes[rel_path] = raw
            current_hashes[rel_path] = compute_sha256(raw)

        added_files = [p for p in current_hashes if p not in existing_hashes]
        updated_files = [
            p
            for p, h in current_hashes.items()
            if p in existing_hashes and existing_hashes[p] != h
        ]
        deleted_files = [p for p in existing_hashes if p not in current_hashes]
        unchanged_files = [
            p
            for p, h in current_hashes.items()
            if p in existing_hashes and existing_hashes[p] == h
        ]

        # Remove stale nodes for deleted and modified files
        stale_files = deleted_files + updated_files
        if stale_files:
            self.store.delete_files(stale_files, repo_id=repo_id)

        # Parse only added + updated files
        changed_set = set(added_files) | set(updated_files)
        parsed_changed: list[ParsedFile] = []
        for rel_path in sorted(changed_set):
            parsed_changed.append(
                self.ast_extractor.parse_source(
                    source_bytes=current_bytes[rel_path],
                    rel_path=rel_path,
                    repo_id=repo_id,
                )
            )

        # Load unchanged nodes so cross-file edges and enrichment remain globally accurate
        unchanged_nodes = self.store.get_code_nodes(
            repo_id=repo_id,
            exclude_commits=True,
        )
        # Reconstruct minimal ParsedFile entries for unchanged files if edges need rebuilding
        all_parsed: list[ParsedFile] = list(parsed_changed)
        if changed_set or deleted_files:
            nodes_by_file: dict[str, list[CodeNode]] = {}
            for node in unchanged_nodes:
                nodes_by_file.setdefault(node.file_path, []).append(node)
            for rel_path in unchanged_files:
                if rel_path in nodes_by_file:
                    # Parse lightweight import map only if needed; cached nodes hold imports/calls
                    all_parsed.append(
                        self.ast_extractor.parse_source(
                            source_bytes=current_bytes[rel_path],
                            rel_path=rel_path,
                            repo_id=repo_id,
                        )
                    )

        # If nothing changed and store + graph already have repo data, short-circuit cleanly
        if not changed_set and not deleted_files and unchanged_nodes and self.graph_store.has_repo(repo_id):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return IngestionStats(
                repo_path=str(repo_root),
                repo_id=repo_id,
                files_scanned=len(py_files),
                files_added=0,
                files_updated=0,
                files_deleted=0,
                files_unchanged=len(unchanged_files),
                nodes_indexed=0,
                edges_indexed=0,
                commits_indexed=0,
                duration_ms=round(elapsed_ms, 2),
            )

        code_nodes: list[CodeNode] = [n for pf in all_parsed for n in pf.nodes]
        code_edges = resolve_repository_edges(all_parsed)

        # Git history extraction & diff-to-AST mapping
        commits = self.git_extractor.extract_commits(
            repo_root=repo_root,
            max_commits=self.git_max_commits,
        )
        commit_nodes, git_edges = map_hunks_to_nodes(
            commits=commits,
            nodes=code_nodes,
            repo_id=repo_id,
        )

        all_edges = code_edges + git_edges
        all_nodes = code_nodes + commit_nodes
        enrich_nodes(all_nodes, all_edges, commits)

        # Determine which nodes actually need re-embedding/upserting (batched for scale)
        nodes_to_upsert = [
            n
            for n in code_nodes
            if n.file_path in changed_set or force_reindex
        ] + commit_nodes

        if nodes_to_upsert:
            batch_size = 512
            has_flush = hasattr(self.store, "flush_index")
            for start in range(0, len(nodes_to_upsert), batch_size):
                batch = nodes_to_upsert[start : start + batch_size]
                texts = [n.enriched_text or n.code_text for n in batch]
                embeddings = self.embedder.embed_batch(texts)
                if has_flush:
                    self.store.upsert_nodes(batch, embeddings, persist_index=False)  # type: ignore[call-arg]
                else:
                    self.store.upsert_nodes(batch, embeddings)
            if has_flush:
                self.store.flush_index(repo_id)  # type: ignore[attr-defined]

        if commits:
            self.store.upsert_commits(commits, repo_id=repo_id)

        self.store.upsert_file_hashes(
            {p: current_hashes[p] for p in changed_set},
            deleted_files=deleted_files,
            repo_id=repo_id,
        )

        # Rebuild & persist deterministic NetworkX graph for this repo_id only
        self.graph_store.rebuild(nodes=all_nodes, edges=all_edges, repo_id=repo_id)
        self.graph_store.save()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IngestionStats(
            repo_path=str(repo_root),
            repo_id=repo_id,
            files_scanned=len(py_files),
            files_added=len(added_files),
            files_updated=len(updated_files),
            files_deleted=len(deleted_files),
            files_unchanged=len(unchanged_files),
            nodes_indexed=len(nodes_to_upsert),
            edges_indexed=len(all_edges),
            commits_indexed=len(commits),
            duration_ms=round(elapsed_ms, 2),
        )
