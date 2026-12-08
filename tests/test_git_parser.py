"""Tests for Git history parsing, diff hunk parsing, and Commit -> AST node mapping."""

from pathlib import Path

from devgraph.ingestion.ast_parser import PythonASTExtractor
from devgraph.ingestion.git_parser import GitHistoryExtractor, map_hunks_to_nodes, parse_diff_hunks
from devgraph.models import EdgeType
from eval.sample_repo import materialize_benchmark_repo


def test_parse_diff_hunks_extracts_line_ranges() -> None:
    diff_text = """@@ -10,4 +12,7 @@
 def parse_token(token):
+    if not token:
+        raise ValueError("empty")
     return {}
"""
    hunks = parse_diff_hunks("auth/jwt.py", diff_text)
    assert len(hunks) == 1
    assert hunks[0].old_start == 10
    assert hunks[0].new_start == 12
    assert hunks[0].new_lines == 7


def test_git_sidecar_maps_commits_to_exact_ast_functions(tmp_path: Path) -> None:
    repo_dir = materialize_benchmark_repo(tmp_path / "repo")
    ast_ext = PythonASTExtractor()
    parsed = [ast_ext.parse_file(f, repo_dir) for f in ast_ext.discover_python_files(repo_dir)]
    code_nodes = [n for pf in parsed for n in pf.nodes]

    git_ext = GitHistoryExtractor()
    commits = git_ext.extract_commits(repo_dir, max_commits=50)
    assert len(commits) == 5

    commit_nodes, git_edges = map_hunks_to_nodes(commits, code_nodes)
    assert len(commit_nodes) == 5

    mod_edges = {
        (e.source_id, e.target_id, e.edge_type)
        for e in git_edges
        if e.edge_type == EdgeType.MODIFIED
    }
    assert (
        "default::commit:a1b2c3d",
        "default::meth:auth/jwt.py:TokenManager.parse_token",
        EdgeType.MODIFIED,
    ) in mod_edges
    assert (
        "default::commit:c3d4e5f",
        "default::fn:billing/invoices.py:calculate_tax",
        EdgeType.MODIFIED,
    ) in mod_edges
