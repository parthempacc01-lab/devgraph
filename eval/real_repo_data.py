"""Materializes a real-repository Git-tracked copy of the DevGraph codebase for retrieval & comparison benchmarks."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from git import Actor, Repo


def _inject_comment_inside_def(file_path: Path, def_marker: str, comment_line: str) -> bool:
    """Insert a non-breaking comment immediately below `def_marker` to produce a real Git diff hunk."""
    text = file_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if def_marker in line:
            # Find the end of signature (the line ending with ':')
            sig_idx = idx
            while sig_idx < len(lines) and not lines[sig_idx].rstrip().endswith(":"):
                sig_idx += 1
            if sig_idx + 1 < len(lines):
                next_line = lines[sig_idx + 1]
                indent = " " * (len(next_line) - len(next_line.lstrip()))
                if not indent:
                    indent = " " * (len(line) - len(line.lstrip()) + 4)
                lines.insert(sig_idx + 1, f"{indent}# {comment_line}")
                file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return True
    return False


def materialize_real_devgraph_repo(target_dir: Path) -> tuple[Path, dict[str, str]]:
    """Copy the real `devgraph/` Python package into `target_dir` and build real Git commits.

    Returns `(repo_dir, commit_hashes_by_tag)`.
    """
    source_pkg = Path(__file__).resolve().parents[1] / "devgraph"
    if not source_pkg.exists():
        raise FileNotFoundError(f"Expected devgraph package at {source_pkg}")

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    dest_pkg = target_dir / "devgraph"
    shutil.copytree(
        source_pkg,
        dest_pkg,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
    )

    repo = Repo.init(target_dir)
    author = Actor("DevGraph Benchmark", "bench@devgraph.local")
    base_time = datetime(2026, 11, 1, 9, 0, tzinfo=timezone(timedelta(hours=0)))

    repo.index.add(["devgraph"])
    repo.index.commit(
        "chore: initial snapshot of devgraph codebase",
        author=author,
        committer=author,
        author_date=base_time,
        commit_date=base_time,
    )

    commit_specs = [
        (
            "ivf_kmeans_probe",
            "devgraph/storage/vector_index.py",
            "def search(",
            "Tune adaptive IVF nprobe cluster scanning for high ANN recall",
            "perf(vector_index): improve IVF k-means++ seeding and adaptive nprobe recall",
            1,
        ),
        (
            "rerank_category_tune",
            "devgraph/retrieval/reranker.py",
            "def rerank(",
            "Adjust category-aware blast-radius and temporal rerank weights",
            "feat(reranker): tune category-aware rerank weights for structural and temporal queries",
            2,
        ),
        (
            "dynamic_call_uncertainty",
            "devgraph/ingestion/ast_parser.py",
            "def _resolve_single_repo_edges(",
            "Label dynamic Python reflection/subscript calls as uncertain",
            "feat(ast): add uncertainty labels for dynamic Python calls and MRO resolution",
            3,
        ),
        (
            "citation_line_verify",
            "devgraph/retrieval/citations.py",
            "def verify_citations(",
            "Verify line-range overlap and commit short hashes against retrieved context",
            "fix(citations): tighten line-range and commit hash citation verification",
            4,
        ),
        (
            "repo_path_allowlist",
            "devgraph/api/security.py",
            "def validate_repo_path(",
            "Enforce resolved allowed_repo_roots boundary check",
            "security(api): enforce strict allowed_repo_roots containment in validate_repo_path",
            5,
        ),
        (
            "sqlite_fts_batch",
            "devgraph/storage/sqlite_store.py",
            "def upsert_nodes(",
            "Batch FTS5 index updates and synchronize IVF vector index",
            "perf(sqlite_store): optimize batch upsert_nodes with FTS5 and IVF index sync",
            6,
        ),
    ]

    commit_hashes_by_tag: dict[str, str] = {}
    for tag, rel_file, marker, inline_note, msg, day_offset in commit_specs:
        fpath = target_dir / rel_file
        if _inject_comment_inside_def(fpath, marker, inline_note):
            ts = base_time + timedelta(days=day_offset)
            repo.index.add([rel_file])
            c = repo.index.commit(
                msg,
                author=author,
                committer=author,
                author_date=ts,
                commit_date=ts,
            )
            commit_hashes_by_tag[tag] = c.hexsha[:7]

    return target_dir, commit_hashes_by_tag
