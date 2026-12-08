"""Contextual chunk enrichment before embedding generation."""

from __future__ import annotations

from collections import defaultdict

from devgraph.models import CodeEdge, CodeNode, CommitRecord, EdgeType, NodeType


def enrich_nodes(
    nodes: list[CodeNode],
    edges: list[CodeEdge],
    commits: list[CommitRecord],
) -> list[CodeNode]:
    """Prepend a structured contextual header to every code node.

    Example header:
    File: auth/jwt.py | Class: TokenManager | Callers: verify_user, refresh_session | Last Modified: 2026-10-12 (Fix expiry edge case)
    """
    node_by_id = {n.node_id: n for n in nodes}
    callers_by_target: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.edge_type == EdgeType.CALLS and edge.source_id in node_by_id:
            caller_name = node_by_id[edge.source_id].symbol_name
            if caller_name not in callers_by_target[edge.target_id]:
                callers_by_target[edge.target_id].append(caller_name)

    latest_commit_by_node: dict[str, tuple[str, str]] = {}
    commit_by_short = {c.short_hash: c for c in commits}
    for edge in edges:
        if edge.edge_type == EdgeType.MODIFIED_BY:
            short_hash = edge.target_id.rsplit(":commit:", 1)[-1]
            commit = commit_by_short.get(short_hash)
            if commit is None:
                continue
            prev = latest_commit_by_node.get(edge.source_id)
            if prev is None or commit.timestamp > prev[0]:
                latest_commit_by_node[edge.source_id] = (commit.timestamp, commit.message)

    for node in nodes:
        if node.node_type == NodeType.COMMIT:
            if not node.enriched_text:
                node.enriched_text = node.code_text
            continue

        parts = [f"File: {node.file_path}"]
        if node.node_type == NodeType.METHOD and node.parent_symbol:
            parts.append(f"Class: {node.parent_symbol}")
        elif node.node_type == NodeType.CLASS:
            parts.append(f"Class: {node.symbol_name}")
        else:
            parts.append(f"Symbol: {node.symbol_name}")

        callers = callers_by_target.get(node.node_id, [])
        if callers:
            parts.append(f"Callers: {', '.join(callers[:6])}")

        last_mod = latest_commit_by_node.get(node.node_id)
        if last_mod:
            ts, msg = last_mod
            parts.append(f"Last Modified: {ts} ({msg})")

        header = " | ".join(parts)
        doc_line = f"\nDocstring: {node.docstring}" if node.docstring else ""
        node.enriched_text = f"{header}{doc_line}\n{node.code_text}"

    return nodes
