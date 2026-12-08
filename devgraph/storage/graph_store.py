"""Persistent NetworkX DiGraph for fast 1-3 hop code & commit graph traversals."""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any

import networkx as nx

from devgraph.models import (
    CodeEdge,
    CodeNode,
    EdgeType,
    NodeType,
    is_external_or_unresolved_id,
    strip_repo_scope,
)


class CodeGraphStore:
    """Thread-safe, multi-repo isolated NetworkX DiGraph with deterministic JSON persistence."""

    def __init__(self, graph_path: Path | str | None = None) -> None:
        self.graph_path = Path(graph_path) if graph_path else None
        self._lock = threading.RLock()
        self.graph: nx.DiGraph = nx.DiGraph()
        if self.graph_path and self.graph_path.exists():
            self.load()

    def has_repo(self, repo_id: str) -> bool:
        with self._lock:
            return any(attrs.get("repo_id") == repo_id for _, attrs in self.graph.nodes(data=True))

    def delete_repo(self, repo_id: str) -> int:
        """Remove all nodes and incident edges belonging to repo_id."""
        with self._lock:
            to_remove = [
                nid for nid, attrs in self.graph.nodes(data=True) if attrs.get("repo_id") == repo_id
            ]
            if to_remove:
                self.graph.remove_nodes_from(to_remove)
            return len(to_remove)

    def rebuild(
        self,
        nodes: list[CodeNode],
        edges: list[CodeEdge],
        repo_id: str | None = None,
    ) -> None:
        """Replace graph state for the target repo_id(s) without disturbing other repositories."""
        with self._lock:
            if repo_id is not None:
                target_repos = {repo_id}
            else:
                target_repos = {n.repo_id for n in nodes}

            if not target_repos and not nodes:
                self.graph = nx.DiGraph()
                return

            g = self.graph.copy()
            to_remove = [
                nid for nid, attrs in g.nodes(data=True) if attrs.get("repo_id") in target_repos
            ]
            if to_remove:
                g.remove_nodes_from(to_remove)

            node_repo_by_id: dict[str, str] = {}
            for node in sorted(nodes, key=lambda n: n.node_id):
                node_repo_by_id[node.node_id] = node.repo_id
                g.add_node(
                    node.node_id,
                    repo_id=node.repo_id,
                    node_type=node.node_type.value,
                    symbol_name=node.symbol_name,
                    qualified_name=node.qualified_name,
                    file_path=node.file_path,
                    start_line=node.start_line,
                    end_line=node.end_line,
                    parent_symbol=node.parent_symbol,
                    language=node.language,
                    metadata=node.metadata,
                )

            for edge in sorted(edges, key=lambda e: (e.source_id, e.target_id, e.edge_type.value)):
                edge_repo = (
                    repo_id
                    or node_repo_by_id.get(edge.source_id)
                    or (edge.source_id.split("::", 1)[0] if "::" in edge.source_id else "default")
                )
                # Ensure synthetic external / unresolved target nodes inherit repo_id for clean isolation
                for endpoint in (edge.source_id, edge.target_id):
                    if endpoint not in g:
                        unscoped = strip_repo_scope(endpoint)
                        kind = (
                            "unresolved"
                            if unscoped.startswith("unresolved:")
                            else ("external" if unscoped.startswith(("ext_mod:", "ext_sym:")) else "unknown")
                        )
                        sym = unscoped.split(":", 1)[1] if ":" in unscoped else unscoped
                        g.add_node(
                            endpoint,
                            repo_id=edge_repo,
                            node_type=kind,
                            symbol_name=sym,
                            qualified_name=sym,
                            file_path="",
                            start_line=0,
                            end_line=0,
                            parent_symbol=None,
                            language="",
                            metadata={},
                        )

                if g.has_edge(edge.source_id, edge.target_id):
                    existing = g[edge.source_id][edge.target_id]
                    types = set(existing.get("edge_types", [existing.get("edge_type")]))
                    types.add(edge.edge_type.value)
                    existing["edge_types"] = sorted(t for t in types if t)
                    existing["weight"] = max(float(existing.get("weight", 1.0)), edge.weight)
                else:
                    g.add_edge(
                        edge.source_id,
                        edge.target_id,
                        repo_id=edge_repo,
                        edge_type=edge.edge_type.value,
                        edge_types=[edge.edge_type.value],
                        weight=edge.weight,
                        confidence=edge.confidence,
                        metadata=edge.metadata,
                    )
            self.graph = g

    def save(self) -> None:
        if not self.graph_path:
            return
        with self._lock:
            self.graph_path.parent.mkdir(parents=True, exist_ok=True)
            data = nx.node_link_data(self.graph, edges="links")
            self.graph_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    def load(self) -> None:
        if not self.graph_path or not self.graph_path.exists():
            return
        with self._lock:
            data = json.loads(self.graph_path.read_text(encoding="utf-8"))
            self.graph = nx.node_link_graph(data, directed=True, multigraph=False, edges="links")

    def _matches_repo(self, attrs: dict[str, Any], repo_id: str | None) -> bool:
        if repo_id is None:
            return True
        return attrs.get("repo_id", "default") == repo_id

    def resolve_symbol_node_ids(self, symbol_or_id: str, repo_id: str | None = None) -> list[str]:
        with self._lock:
            if symbol_or_id in self.graph:
                if self._matches_repo(self.graph.nodes[symbol_or_id], repo_id):
                    return [symbol_or_id]
            if repo_id is not None:
                scoped = f"{repo_id}::{symbol_or_id}"
                if scoped in self.graph:
                    return [scoped]

            lowered = symbol_or_id.lower()
            exact: list[str] = []
            partial: list[str] = []
            for nid, attrs in self.graph.nodes(data=True):
                if not self._matches_repo(attrs, repo_id):
                    continue
                if attrs.get("node_type") in ("external", "unresolved"):
                    continue
                sym = str(attrs.get("symbol_name", "")).lower()
                qname = str(attrs.get("qualified_name", "")).lower()
                unscoped = strip_repo_scope(nid).lower()
                if sym == lowered or qname == lowered or unscoped == lowered:
                    exact.append(nid)
                elif lowered in sym or lowered in qname:
                    partial.append(nid)
            return exact or partial

    def get_blast_radius(
        self,
        node_id: str,
        hops: int = 2,
        repo_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute upstream callers, downstream callees, subclasses, and resolution confidence."""
        with self._lock:
            resolved_id = node_id
            if resolved_id not in self.graph or not self._matches_repo(
                self.graph.nodes[resolved_id], repo_id
            ):
                matches = self.resolve_symbol_node_ids(node_id, repo_id=repo_id)
                if not matches:
                    return {
                        "root": node_id,
                        "repo_id": repo_id,
                        "found": False,
                        "upstream_callers": [],
                        "downstream_callees": [],
                        "subclasses": [],
                        "ambiguous_links": [],
                        "unresolved_links": [],
                        "confidence_summary": {"resolved": 0, "ambiguous": 0, "unresolved": 0},
                    }
                resolved_id = matches[0]

            upstream = self._bfs_directed(
                resolved_id,
                hops=hops,
                reverse=True,
                allowed_types={EdgeType.CALLS.value, EdgeType.IMPORTS.value},
                repo_id=repo_id,
            )
            downstream = self._bfs_directed(
                resolved_id,
                hops=hops,
                reverse=False,
                allowed_types={EdgeType.CALLS.value, EdgeType.IMPORTS.value},
                repo_id=repo_id,
            )
            subclasses = self._bfs_directed(
                resolved_id,
                hops=hops,
                reverse=True,
                allowed_types={EdgeType.INHERITS.value},
                repo_id=repo_id,
            )

            unresolved_links: list[dict[str, Any]] = []
            ambiguous_links: list[dict[str, Any]] = []
            conf_counts = {"resolved": 0, "ambiguous": 0, "unresolved": 0}

            for item in upstream + downstream + subclasses:
                c = item.get("confidence", "resolved")
                if c in conf_counts:
                    conf_counts[c] += 1
                if c == "ambiguous":
                    ambiguous_links.append(item)

            # Collect unresolved calls from root & traversed nodes
            traversed_ids = [resolved_id] + [d["node_id"] for d in downstream[:10]]
            seen_unresolved: set[tuple[str, str]] = set()
            for nid in traversed_ids:
                if nid not in self.graph:
                    continue
                n_attrs = self.graph.nodes[nid]
                for dst in self.graph.successors(nid):
                    edata = self.graph[nid][dst]
                    if edata.get("confidence") == "unresolved":
                        emeta = edata.get("metadata", {}) or {}
                        raw_call = emeta.get(
                            "raw_call", self.graph.nodes[dst].get("symbol_name", dst)
                        )
                        key = (nid, raw_call)
                        if key not in seen_unresolved:
                            seen_unresolved.add(key)
                            conf_counts["unresolved"] += 1
                            unresolved_links.append(
                                {
                                    "source_id": nid,
                                    "source_symbol": n_attrs.get("symbol_name"),
                                    "file_path": n_attrs.get("file_path"),
                                    "raw_call": raw_call,
                                    "reason": emeta.get("resolution_reason", "no_static_match"),
                                    "uncertain": True,
                                    "uncertainty_kind": emeta.get("uncertainty_kind", "unresolved_dynamic"),
                                    "uncertainty_label": emeta.get(
                                        "uncertainty_label",
                                        "Uncertain (unresolved/dynamic Python call)",
                                    ),
                                }
                            )

            root_attrs = self.graph.nodes[resolved_id]
            return {
                "root": resolved_id,
                "repo_id": root_attrs.get("repo_id", repo_id or "default"),
                "symbol_name": root_attrs.get("symbol_name"),
                "file_path": root_attrs.get("file_path"),
                "found": True,
                "hops": hops,
                "upstream_callers": upstream,
                "downstream_callees": downstream,
                "subclasses": subclasses,
                "ambiguous_links": ambiguous_links,
                "unresolved_links": unresolved_links,
                "confidence_summary": conf_counts,
                "total_impacted": len({x["node_id"] for x in upstream + subclasses}),
            }

    def _bfs_directed(
        self,
        start_id: str,
        hops: int,
        reverse: bool,
        allowed_types: set[str],
        repo_id: str | None = None,
    ) -> list[dict[str, Any]]:
        visited: set[str] = {start_id}
        queue: deque[tuple[str, int]] = deque([(start_id, 0)])
        results: list[dict[str, Any]] = []

        while queue:
            curr, depth = queue.popleft()
            if depth >= hops:
                continue
            neighbors = (
                self.graph.predecessors(curr) if reverse else self.graph.successors(curr)
            )
            for nb in neighbors:
                if nb in visited or nb not in self.graph:
                    continue
                if is_external_or_unresolved_id(nb):
                    continue
                attrs = self.graph.nodes[nb]
                if not self._matches_repo(attrs, repo_id):
                    continue
                edge_data = self.graph[nb][curr] if reverse else self.graph[curr][nb]
                etypes = set(edge_data.get("edge_types", [edge_data.get("edge_type")]))
                if not (etypes & allowed_types):
                    continue
                visited.add(nb)
                emeta = edge_data.get("metadata", {}) or {}
                results.append(
                    {
                        "node_id": nb,
                        "symbol_name": attrs.get("symbol_name"),
                        "file_path": attrs.get("file_path"),
                        "node_type": attrs.get("node_type"),
                        "distance": depth + 1,
                        "edge_types": sorted(etypes & allowed_types),
                        "confidence": edge_data.get("confidence", "resolved"),
                        "weight": edge_data.get("weight", 1.0),
                        "candidate_count": emeta.get("candidate_count", 1),
                        "resolution_reason": emeta.get("resolution_reason", ""),
                    }
                )
                queue.append((nb, depth + 1))
        return results

    def get_node_links(self, node_id: str) -> list[dict[str, Any]]:
        """Return outgoing and incoming edges with confidence metadata for a node."""
        with self._lock:
            if node_id not in self.graph:
                return []
            links: list[dict[str, Any]] = []
            for dst in self.graph.successors(node_id):
                edata = self.graph[node_id][dst]
                etypes = edata.get("edge_types", [edata.get("edge_type")])
                if EdgeType.CONTAINS.value in etypes and len(etypes) == 1:
                    continue
                dst_attrs = self.graph.nodes.get(dst, {})
                emeta = edata.get("metadata", {}) or {}
                links.append(
                    {
                        "direction": "outgoing",
                        "target_id": dst,
                        "target_symbol": dst_attrs.get("symbol_name", strip_repo_scope(dst)),
                        "edge_types": etypes,
                        "confidence": edata.get("confidence", "resolved"),
                        "weight": edata.get("weight", 1.0),
                        "candidate_count": emeta.get("candidate_count", 1),
                        "raw_call": emeta.get("raw_call"),
                        "resolution_reason": emeta.get("resolution_reason", ""),
                        "uncertain": bool(
                            emeta.get("uncertain", edata.get("confidence") in ("ambiguous", "unresolved"))
                        ),
                        "uncertainty_label": emeta.get("uncertainty_label", ""),
                    }
                )
            for src in self.graph.predecessors(node_id):
                edata = self.graph[src][node_id]
                etypes = edata.get("edge_types", [edata.get("edge_type")])
                if EdgeType.CONTAINS.value in etypes and len(etypes) == 1:
                    continue
                src_attrs = self.graph.nodes.get(src, {})
                emeta = edata.get("metadata", {}) or {}
                links.append(
                    {
                        "direction": "incoming",
                        "source_id": src,
                        "source_symbol": src_attrs.get("symbol_name", strip_repo_scope(src)),
                        "edge_types": etypes,
                        "confidence": edata.get("confidence", "resolved"),
                        "weight": edata.get("weight", 1.0),
                        "candidate_count": emeta.get("candidate_count", 1),
                    }
                )
            return links

    def get_recent_commits(
        self,
        node_id: str,
        limit: int = 5,
        repo_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent commits linked via MODIFIED_BY edges for a symbol (or its module)."""
        with self._lock:
            resolved_id = node_id
            if resolved_id not in self.graph or not self._matches_repo(
                self.graph.nodes[resolved_id], repo_id
            ):
                matches = self.resolve_symbol_node_ids(node_id, repo_id=repo_id)
                if not matches:
                    return []
                resolved_id = matches[0]

            commits: list[dict[str, Any]] = []
            seen: set[str] = set()
            for target in self.graph.successors(resolved_id):
                edge_data = self.graph[resolved_id][target]
                etypes = set(edge_data.get("edge_types", [edge_data.get("edge_type")]))
                if EdgeType.MODIFIED_BY.value not in etypes:
                    continue
                attrs = self.graph.nodes.get(target, {})
                if attrs.get("node_type") != NodeType.COMMIT.value or target in seen:
                    continue
                seen.add(target)
                meta = attrs.get("metadata", {})
                commits.append(
                    {
                        "node_id": target,
                        "short_hash": meta.get("short_hash", attrs.get("symbol_name")),
                        "commit_hash": meta.get("commit_hash", attrs.get("qualified_name")),
                        "timestamp": meta.get("timestamp", ""),
                        "author": meta.get("author", ""),
                        "message": meta.get("message", ""),
                    }
                )
            commits.sort(key=lambda c: c.get("timestamp", ""), reverse=True)
            return commits[:limit]

    def get_1hop_expansion_ids(self, node_id: str, max_neighbors: int = 6) -> list[str]:
        """Pull 1-hop CALLS dependencies/callers and latest MODIFIED_BY commit nodes."""
        with self._lock:
            if node_id not in self.graph:
                return []
            expanded: list[str] = []
            for dst in self.graph.successors(node_id):
                if is_external_or_unresolved_id(dst):
                    continue
                edata = self.graph[node_id][dst]
                etypes = set(edata.get("edge_types", []))
                if etypes & {EdgeType.CALLS.value, EdgeType.INHERITS.value}:
                    if dst in self.graph:
                        expanded.append(dst)
            for src in self.graph.predecessors(node_id):
                if is_external_or_unresolved_id(src):
                    continue
                etypes = set(self.graph[src][node_id].get("edge_types", []))
                if EdgeType.CALLS.value in etypes and src not in expanded:
                    expanded.append(src)
            repo_id = self.graph.nodes[node_id].get("repo_id")
            commits = self.get_recent_commits(node_id, limit=2, repo_id=repo_id)
            for c in commits:
                cid = c["node_id"]
                if cid not in expanded:
                    expanded.append(cid)
            return expanded[:max_neighbors]

    def detect_circular_dependencies(self, repo_id: str | None = None) -> list[list[str]]:
        """Find simple cycles in the internal IMPORTS subgraph (optionally scoped to repo_id)."""
        with self._lock:
            imp_graph = nx.DiGraph()
            for u, v, data in self.graph.edges(data=True):
                if is_external_or_unresolved_id(v) or is_external_or_unresolved_id(u):
                    continue
                if repo_id is not None:
                    if (
                        self.graph.nodes[u].get("repo_id") != repo_id
                        or self.graph.nodes[v].get("repo_id") != repo_id
                    ):
                        continue
                etypes = set(data.get("edge_types", [data.get("edge_type")]))
                if EdgeType.IMPORTS.value in etypes:
                    imp_graph.add_edge(u, v)
            return list(nx.simple_cycles(imp_graph))

    def get_highly_coupled_modules(
        self,
        top_n: int = 10,
        repo_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rank internal code nodes by total degree (fan-in + fan-out)."""
        with self._lock:
            ranked: list[dict[str, Any]] = []
            for nid, attrs in self.graph.nodes(data=True):
                if not self._matches_repo(attrs, repo_id):
                    continue
                if attrs.get("node_type") in (NodeType.COMMIT.value, "external", "unresolved"):
                    continue
                if is_external_or_unresolved_id(nid):
                    continue
                in_deg = self.graph.in_degree(nid)
                out_deg = self.graph.out_degree(nid)
                ranked.append(
                    {
                        "node_id": nid,
                        "repo_id": attrs.get("repo_id", "default"),
                        "symbol_name": attrs.get("symbol_name"),
                        "file_path": attrs.get("file_path"),
                        "node_type": attrs.get("node_type"),
                        "in_degree": in_deg,
                        "out_degree": out_deg,
                        "total_degree": in_deg + out_deg,
                    }
                )
            ranked.sort(key=lambda r: r["total_degree"], reverse=True)
            return ranked[:top_n]

    def get_repo_counts(self, repo_id: str | None = None) -> tuple[int, int]:
        """Return (node_count, edge_count) optionally filtered by repo_id."""
        with self._lock:
            if repo_id is None:
                return self.graph.number_of_nodes(), self.graph.number_of_edges()
            node_ids = {
                nid for nid, attrs in self.graph.nodes(data=True) if attrs.get("repo_id") == repo_id
            }
            edge_count = sum(
                1 for u, v in self.graph.edges() if u in node_ids and v in node_ids
            )
            return len(node_ids), edge_count

    def get_visualization_subgraph(
        self,
        repo_id: str = "default",
        center: str | None = None,
        hops: int = 2,
        max_nodes: int = 80,
        include_commits: bool = False,
        include_uncertain: bool = True,
    ) -> dict[str, Any]:
        """Return a 1-2 hop centered, cluster-annotated subgraph for the web UI."""
        with self._lock:
            # Build top symbol list for UI picker
            symbol_candidates: list[tuple[int, int, str, str, str]] = []
            for nid, attrs in self.graph.nodes(data=True):
                if not self._matches_repo(attrs, repo_id):
                    continue
                ntype = attrs.get("node_type")
                if ntype in ("external", "unresolved", NodeType.COMMIT.value):
                    continue
                deg = self.graph.in_degree(nid) + self.graph.out_degree(nid)
                type_prio = 1 if ntype in (NodeType.FUNCTION.value, NodeType.METHOD.value, NodeType.CLASS.value) else 0
                symbol_candidates.append((type_prio, deg, nid, str(attrs.get("symbol_name") or ""), str(attrs.get("file_path") or "")))
            symbol_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
            available_symbols = [
                {"id": nid, "label": sym, "file_path": fp, "degree": deg}
                for _, deg, nid, sym, fp in symbol_candidates[:30]
                if sym
            ]

            root: str | None = None
            if center:
                matches = self.resolve_symbol_node_ids(center, repo_id=repo_id)
                if matches:
                    root = matches[0]
            if root is None and symbol_candidates:
                # Default to 1-2 hops around the most connected symbol instead of dumping the whole repo
                root = symbol_candidates[0][2]

            selected_ids: list[str] = []
            hop_distance: dict[str, int] = {}
            if root is not None and root in self.graph:
                hop_distance[root] = 0
                queue: deque[tuple[str, int]] = deque([(root, 0)])
                while queue and len(hop_distance) < max_nodes:
                    curr, depth = queue.popleft()
                    if depth >= hops:
                        continue
                    # Prioritize semantic edges (CALLS, INHERITS, IMPORTS, MODIFIED_BY) before CONTAINS
                    raw_neighbors: list[tuple[int, str]] = []
                    for nb in self.graph.successors(curr):
                        edata = self.graph[curr][nb]
                        etypes = set(edata.get("edge_types", [edata.get("edge_type")]))
                        prio = 0 if etypes == {EdgeType.CONTAINS.value} else 1
                        raw_neighbors.append((prio, nb))
                    for nb in self.graph.predecessors(curr):
                        edata = self.graph[nb][curr]
                        etypes = set(edata.get("edge_types", [edata.get("edge_type")]))
                        prio = 0 if etypes == {EdgeType.CONTAINS.value} else 1
                        raw_neighbors.append((prio, nb))
                    raw_neighbors.sort(key=lambda x: x[0], reverse=True)

                    for _, nb in raw_neighbors:
                        if nb in hop_distance or nb not in self.graph:
                            continue
                        attrs = self.graph.nodes[nb]
                        if not self._matches_repo(attrs, repo_id):
                            continue
                        ntype = attrs.get("node_type")
                        if ntype == "external":
                            continue
                        if not include_uncertain and ntype == "unresolved":
                            continue
                        if not include_commits and ntype == NodeType.COMMIT.value:
                            continue
                        hop_distance[nb] = depth + 1
                        queue.append((nb, depth + 1))
                        if len(hop_distance) >= max_nodes:
                            break
                selected_ids = list(hop_distance.keys())

            selected_set = set(selected_ids)

            def _cluster_of(attrs: dict[str, Any]) -> str:
                ntype = attrs.get("node_type", "unknown")
                if ntype in ("unresolved", "external"):
                    return "uncertain / dynamic"
                if ntype == NodeType.COMMIT.value:
                    return "git commits"
                fpath = str(attrs.get("file_path") or "").replace("\\", "/")
                if "/" in fpath:
                    return fpath.rsplit("/", 1)[0]
                return fpath or "root"

            vis_nodes = []
            clusters_set: set[str] = set()
            for nid in selected_ids:
                attrs = self.graph.nodes[nid]
                cluster_name = _cluster_of(attrs)
                clusters_set.add(cluster_name)
                uncertain_out = 0
                for dst in self.graph.successors(nid):
                    ed = self.graph[nid][dst]
                    em = ed.get("metadata", {}) or {}
                    if em.get("uncertain") or ed.get("confidence") in ("ambiguous", "unresolved"):
                        uncertain_out += 1
                vis_nodes.append(
                    {
                        "id": nid,
                        "label": attrs.get("symbol_name") or strip_repo_scope(nid),
                        "qualified_name": attrs.get("qualified_name", ""),
                        "node_type": attrs.get("node_type", "unknown"),
                        "file_path": attrs.get("file_path", ""),
                        "start_line": attrs.get("start_line", 0),
                        "end_line": attrs.get("end_line", 0),
                        "language": attrs.get("language", ""),
                        "degree": self.graph.in_degree(nid) + self.graph.out_degree(nid),
                        "hop": hop_distance.get(nid, 0),
                        "is_center": nid == root,
                        "cluster": cluster_name,
                        "uncertain_calls": uncertain_out,
                    }
                )

            vis_edges = []
            for u, v, edata in self.graph.edges(data=True):
                if u in selected_set and v in selected_set:
                    etypes = edata.get("edge_types", [edata.get("edge_type")])
                    emeta = edata.get("metadata", {}) or {}
                    conf = edata.get("confidence", "resolved")
                    is_uncertain = bool(emeta.get("uncertain", conf in ("ambiguous", "unresolved")))
                    vis_edges.append(
                        {
                            "source": u,
                            "target": v,
                            "edge_types": etypes,
                            "confidence": conf,
                            "uncertain": is_uncertain,
                            "uncertainty_label": emeta.get("uncertainty_label", ""),
                            "raw_call": emeta.get("raw_call", ""),
                            "resolution_reason": emeta.get("resolution_reason", ""),
                            "weight": edata.get("weight", 1.0),
                            "candidate_count": emeta.get("candidate_count", 1),
                        }
                    )

            resolved_center_info = None
            if root and root in self.graph:
                rattrs = self.graph.nodes[root]
                resolved_center_info = {
                    "id": root,
                    "label": rattrs.get("symbol_name") or strip_repo_scope(root),
                    "qualified_name": rattrs.get("qualified_name", ""),
                    "file_path": rattrs.get("file_path", ""),
                }

            return {
                "repo_id": repo_id,
                "center": center,
                "resolved_center": resolved_center_info,
                "hops": hops,
                "clusters": sorted(clusters_set),
                "available_symbols": available_symbols,
                "nodes": vis_nodes,
                "edges": vis_edges,
            }
