"""Git history parser and diff-hunk-to-AST-node mapper."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Iterable

from devgraph.models import CodeEdge, CodeNode, CommitRecord, DiffHunk, EdgeType, NodeType, make_node_id

logger = logging.getLogger(__name__)

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def parse_diff_hunks(file_path: str, diff_text: str) -> list[DiffHunk]:
    """Extract line-range hunks from unified diff text."""
    hunks: list[DiffHunk] = []
    matches = list(HUNK_HEADER_RE.finditer(diff_text))
    for idx, m in enumerate(matches):
        old_start = int(m.group(1))
        old_lines = int(m.group(2)) if m.group(2) is not None else 1
        new_start = int(m.group(3))
        new_lines = int(m.group(4)) if m.group(4) is not None else 1
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(diff_text)
        patch = diff_text[m.start() : end_pos].strip()
        hunks.append(
            DiffHunk(
                file_path=file_path,
                old_start=old_start,
                old_lines=old_lines,
                new_start=new_start,
                new_lines=new_lines,
                patch=patch[:2000],
            )
        )
    return hunks


def map_hunks_to_nodes(
    commits: list[CommitRecord],
    nodes: Iterable[CodeNode],
    repo_id: str = "default",
) -> tuple[list[CodeNode], list[CodeEdge]]:
    """Create COMMIT CodeNodes and Commit <-> AST node MODIFIED/MODIFIED_BY edges."""
    nodes_by_file: dict[str, list[CodeNode]] = {}
    module_ids: set[str] = set()
    for node in nodes:
        if node.node_type == NodeType.MODULE:
            module_ids.add(node.node_id)
        elif node.node_type in (NodeType.FUNCTION, NodeType.METHOD, NodeType.CLASS):
            nodes_by_file.setdefault(node.file_path, []).append(node)

    commit_nodes: list[CodeNode] = []
    edges: list[CodeEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    for commit in commits:
        commit_node_id = make_node_id(repo_id, "commit", commit.short_hash)
        files_summary = ", ".join(commit.changed_files[:10])
        hunk_snippets = "\n".join(h.patch[:400] for h in commit.hunks[:5] if h.patch)
        commit_text = (
            f"Commit {commit.short_hash} ({commit.timestamp}) by {commit.author}\n"
            f"Message: {commit.message}\n"
            f"Changed files: {files_summary}\n"
            f"{hunk_snippets}"
        ).strip()

        commit_nodes.append(
            CodeNode(
                node_id=commit_node_id,
                repo_id=repo_id,
                node_type=NodeType.COMMIT,
                symbol_name=commit.short_hash,
                qualified_name=commit.commit_hash,
                file_path=commit.changed_files[0] if commit.changed_files else "<git>",
                start_line=1,
                end_line=max(1, len(commit_text.splitlines())),
                parent_symbol=commit.author,
                docstring=commit.message,
                code_text=commit_text,
                enriched_text=commit_text,
                file_hash=commit.commit_hash,
                language="git",
                metadata={
                    "commit_hash": commit.commit_hash,
                    "short_hash": commit.short_hash,
                    "author": commit.author,
                    "timestamp": commit.timestamp,
                    "message": commit.message,
                    "changed_files": commit.changed_files,
                },
            )
        )

        modified_ids: list[str] = []
        for hunk in commit.hunks:
            h_start = hunk.new_start
            h_end = hunk.new_start + max(1, hunk.new_lines) - 1
            for node in nodes_by_file.get(hunk.file_path, []):
                if node.start_line <= h_end and node.end_line >= h_start:
                    modified_ids.append(node.node_id)
                    for src, dst, etype in (
                        (commit_node_id, node.node_id, EdgeType.MODIFIED),
                        (node.node_id, commit_node_id, EdgeType.MODIFIED_BY),
                    ):
                        key = (src, dst, etype.value)
                        if key not in seen_edges:
                            seen_edges.add(key)
                            edges.append(
                                CodeEdge(
                                    source_id=src,
                                    target_id=dst,
                                    edge_type=etype,
                                    weight=1.0,
                                    confidence="resolved",
                                    metadata={
                                        "timestamp": commit.timestamp,
                                        "short_hash": commit.short_hash,
                                        "message": commit.message,
                                        "author": commit.author,
                                    },
                                )
                            )

        # Fallback: if a changed file has no line-hunk overlap (e.g., deleted or non-AST line), link module node
        if not modified_ids:
            for fpath in commit.changed_files:
                mod_id = make_node_id(repo_id, "mod", fpath)
                if mod_id not in module_ids:
                    continue
                for src, dst, etype in (
                    (commit_node_id, mod_id, EdgeType.MODIFIED),
                    (mod_id, commit_node_id, EdgeType.MODIFIED_BY),
                ):
                    key = (src, dst, etype.value)
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append(
                            CodeEdge(
                                source_id=src,
                                target_id=dst,
                                edge_type=etype,
                                weight=0.6,
                                confidence="resolved",
                                metadata={
                                    "timestamp": commit.timestamp,
                                    "short_hash": commit.short_hash,
                                    "message": commit.message,
                                    "author": commit.author,
                                },
                            )
                        )
        commit.modified_node_ids = sorted(set(modified_ids))

    return commit_nodes, edges


class GitHistoryExtractor:
    """Extracts commit history and diff hunks from a local Git repository."""

    def extract_commits(self, repo_root: Path, max_commits: int = 500) -> list[CommitRecord]:
        # Optional sidecar JSON log allows reproducible git-history replay without git CLI
        sidecar = repo_root / ".devgraph_commits.json"
        if not (repo_root / ".git").exists() and sidecar.exists():
            return self._load_sidecar(sidecar, max_commits)

        if not (repo_root / ".git").exists():
            logger.info("No .git directory found at %s; skipping git extraction", repo_root)
            return []

        try:
            from git import Repo  # type: ignore
        except Exception as exc:  # pragma: no cover
            logger.warning("GitPython unavailable (%s); checking sidecar", exc)
            return self._load_sidecar(sidecar, max_commits) if sidecar.exists() else []

        try:
            repo = Repo(str(repo_root), search_parent_directories=True)
            commits: list[CommitRecord] = []
            for commit in repo.iter_commits(max_count=max_commits):
                changed_files: list[str] = []
                renames: dict[str, str] = {}
                hunks: list[DiffHunk] = []

                if commit.parents:
                    diffs = commit.parents[0].diff(commit, create_patch=True, unified=0)
                else:
                    # Root commit: diff against empty tree
                    diffs = commit.diff("4b825dc642cb6eb9a060e54bf8d69288fbee4904", create_patch=True, R=True)

                for diff_item in diffs:
                    fpath = (diff_item.b_path or diff_item.a_path or "").replace("\\", "/")
                    if not fpath:
                        continue
                    changed_files.append(fpath)
                    if diff_item.renamed and diff_item.a_path and diff_item.b_path:
                        renames[diff_item.a_path.replace("\\", "/")] = fpath
                    raw_diff = diff_item.diff
                    if isinstance(raw_diff, bytes):
                        diff_text = raw_diff.decode("utf-8", errors="replace")
                    else:
                        diff_text = raw_diff or ""
                    if diff_text:
                        hunks.extend(parse_diff_hunks(fpath, diff_text))

                commits.append(
                    CommitRecord(
                        commit_hash=commit.hexsha,
                        short_hash=commit.hexsha[:7],
                        parent_hashes=[p.hexsha for p in commit.parents],
                        author=commit.author.name or "unknown",
                        timestamp=commit.committed_datetime.date().isoformat(),
                        message=commit.message.strip().splitlines()[0] if commit.message else "",
                        changed_files=sorted(set(changed_files)),
                        renames=renames,
                        hunks=hunks,
                    )
                )
            return commits
        except Exception as exc:
            logger.warning("Failed extracting git history from %s: %s", repo_root, exc)
            return self._load_sidecar(sidecar, max_commits) if sidecar.exists() else []

    @staticmethod
    def _load_sidecar(sidecar_path: Path, max_commits: int) -> list[CommitRecord]:
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))
        records = [CommitRecord.model_validate(item) for item in data[:max_commits]]
        for r in records:
            if not r.short_hash:
                r.short_hash = r.commit_hash[:7]
        return records
