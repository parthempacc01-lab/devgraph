"""Embedded SQLite + FTS5 BM25 + IVF-Flat ANN vector store (local zero-setup mode)."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from devgraph.models import CodeNode, CommitRecord, NodeType, RegisteredRepo, RetrievedChunk
from devgraph.storage.base import BaseHybridStore
from devgraph.storage.migrations import apply_sqlite_migrations, get_sqlite_schema_version
from devgraph.storage.vector_index import MultiRepoVectorIndex

FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _build_fts_query(raw_query: str) -> str:
    """Build a safe SQLite FTS5 OR query from identifier/natural-language tokens."""
    tokens: list[str] = []
    for tok in FTS_TOKEN_RE.findall(raw_query):
        low = tok.lower()
        if len(low) >= 2 and low not in tokens:
            tokens.append(low)
        for part in tok.split("_"):
            for cp in CAMEL_RE.split(part):
                cpl = cp.lower()
                if len(cpl) >= 2 and cpl not in tokens:
                    tokens.append(cpl)
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:24])


def _expand_for_fts(text: str) -> str:
    """Append split camelCase/snake_case sub-tokens so FTS5 matches both exact and partial identifiers."""
    extra: list[str] = []
    for tok in FTS_TOKEN_RE.findall(text):
        if "_" in tok:
            extra.extend(p for p in tok.split("_") if len(p) >= 2)
        for cp in CAMEL_RE.split(tok):
            if len(cp) >= 2 and cp != tok:
                extra.append(cp)
    if not extra:
        return text
    return f"{text}\n{' '.join(extra)}"


class SQLiteHybridStore(BaseHybridStore):
    """Thread-safe SQLite + FTS5 + IVF-Flat ANN vector hybrid store."""

    def __init__(self, db_path: Path | str = ":memory:", embedding_dim: int = 384) -> None:
        self.db_path = str(db_path)
        index_dir: Path | None = None
        if self.db_path != ":memory:":
            p = Path(self.db_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            index_dir = p.parent / "vector_index"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.vector_index = MultiRepoVectorIndex(index_dir=index_dir, dim=embedding_dim)
        self._hydrated_repos: set[str] = set()
        self.initialize()

    def initialize(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            apply_sqlite_migrations(self._conn)

    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def schema_version(self) -> int:
        with self._lock:
            return get_sqlite_schema_version(self._conn)

    def register_repo(self, repo: RegisteredRepo) -> RegisteredRepo:
        now = repo.created_at or datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO repos (repo_id, name, root_path, created_at, last_ingested_at, status, stats_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repo_id) DO UPDATE SET
                    name = excluded.name,
                    root_path = excluded.root_path,
                    last_ingested_at = COALESCE(excluded.last_ingested_at, repos.last_ingested_at),
                    status = excluded.status,
                    stats_json = excluded.stats_json
                """,
                (
                    repo.repo_id,
                    repo.name,
                    repo.root_path,
                    now,
                    repo.last_ingested_at,
                    repo.status,
                    json.dumps(repo.stats),
                ),
            )
            self._conn.commit()
        return repo.model_copy(update={"created_at": now})

    def get_repo(self, repo_id: str) -> RegisteredRepo | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM repos WHERE repo_id = ?",
                (repo_id,),
            ).fetchone()
            if row is None:
                return None
            return RegisteredRepo(
                repo_id=row["repo_id"],
                name=row["name"],
                root_path=row["root_path"],
                created_at=row["created_at"],
                last_ingested_at=row["last_ingested_at"],
                status=row["status"],
                stats=json.loads(row["stats_json"] or "{}"),
            )

    def list_repos(self) -> list[RegisteredRepo]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM repos ORDER BY created_at DESC").fetchall()
            return [
                RegisteredRepo(
                    repo_id=r["repo_id"],
                    name=r["name"],
                    root_path=r["root_path"],
                    created_at=r["created_at"],
                    last_ingested_at=r["last_ingested_at"],
                    status=r["status"],
                    stats=json.loads(r["stats_json"] or "{}"),
                )
                for r in rows
            ]

    def delete_repo(self, repo_id: str) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM code_nodes_fts WHERE repo_id = ?", (repo_id,))
            c1 = cur.execute("DELETE FROM code_nodes WHERE repo_id = ?", (repo_id,)).rowcount
            cur.execute("DELETE FROM file_hashes WHERE repo_id = ?", (repo_id,))
            cur.execute("DELETE FROM commits WHERE repo_id = ?", (repo_id,))
            c2 = cur.execute("DELETE FROM repos WHERE repo_id = ?", (repo_id,)).rowcount
            self._conn.commit()
            self.vector_index.delete_repo(repo_id)
            self._hydrated_repos.discard(repo_id)
            return (c1 + c2) > 0

    def get_file_hashes(self, repo_id: str = "default") -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT file_path, file_hash FROM file_hashes WHERE repo_id = ?",
                (repo_id,),
            ).fetchall()
            return {r["file_path"]: r["file_hash"] for r in rows}

    def upsert_file_hashes(
        self,
        hashes: dict[str, str],
        deleted_files: list[str] | None = None,
        repo_id: str = "default",
    ) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if deleted_files:
                cur.executemany(
                    "DELETE FROM file_hashes WHERE repo_id = ? AND file_path = ?",
                    [(repo_id, fp) for fp in deleted_files],
                )
            if hashes:
                cur.executemany(
                    """
                    INSERT INTO file_hashes (repo_id, file_path, file_hash)
                    VALUES (?, ?, ?)
                    ON CONFLICT(repo_id, file_path) DO UPDATE SET file_hash = excluded.file_hash
                    """,
                    [(repo_id, fp, fh) for fp, fh in hashes.items()],
                )
            self._conn.commit()

    def delete_files(self, file_paths: list[str], repo_id: str = "default") -> None:
        if not file_paths:
            return
        with self._lock:
            cur = self._conn.cursor()
            node_ids: list[str] = []
            # Chunk IN-clauses to stay safely below SQLite parameter limit
            for start in range(0, len(file_paths), 500):
                batch = file_paths[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = cur.execute(
                    f"SELECT node_id FROM code_nodes WHERE repo_id = ? AND file_path IN ({placeholders})",
                    [repo_id, *batch],
                ).fetchall()
                node_ids.extend(r["node_id"] for r in rows)

            if node_ids:
                for start in range(0, len(node_ids), 500):
                    id_batch = node_ids[start : start + 500]
                    id_ph = ",".join("?" for _ in id_batch)
                    cur.execute(
                        f"DELETE FROM code_nodes_fts WHERE repo_id = ? AND node_id IN ({id_ph})",
                        [repo_id, *id_batch],
                    )
                    cur.execute(
                        f"DELETE FROM code_nodes WHERE repo_id = ? AND node_id IN ({id_ph})",
                        [repo_id, *id_batch],
                    )
                self.vector_index.delete_ids(repo_id, node_ids)
            self._conn.commit()

    def upsert_nodes(
        self,
        nodes: list[CodeNode],
        embeddings: list[list[float]],
        persist_index: bool = True,
    ) -> None:
        if not nodes:
            return
        with self._lock:
            cur = self._conn.cursor()
            nodes_by_repo: dict[str, list[tuple[CodeNode, list[float]]]] = {}
            for node, emb in zip(nodes, embeddings, strict=True):
                nodes_by_repo.setdefault(node.repo_id, []).append((node, emb))

            for repo_id, pairs in nodes_by_repo.items():
                self._ensure_vector_index_hydrated(repo_id)
                node_ids = [n.node_id for n, _ in pairs]
                for start in range(0, len(node_ids), 500):
                    id_batch = node_ids[start : start + 500]
                    id_ph = ",".join("?" for _ in id_batch)
                    cur.execute(
                        f"DELETE FROM code_nodes_fts WHERE repo_id = ? AND node_id IN ({id_ph})",
                        [repo_id, *id_batch],
                    )

                node_rows = []
                fts_rows = []
                vec_entries: list[tuple[str, str, str, str]] = []
                vec_list: list[list[float]] = []

                for node, emb in pairs:
                    meta = dict(node.metadata)
                    meta.update(
                        {
                            "decorators": node.decorators,
                            "imports": node.imports,
                            "calls": node.calls,
                            "bases": node.bases,
                        }
                    )
                    emb_arr = np.asarray(emb, dtype=np.float32)
                    emb_blob = emb_arr.tobytes()
                    node_rows.append(
                        (
                            node.node_id,
                            node.repo_id,
                            node.node_type.value,
                            node.symbol_name,
                            node.qualified_name,
                            node.file_path,
                            node.start_line,
                            node.end_line,
                            node.parent_symbol,
                            node.docstring,
                            node.code_text,
                            node.enriched_text,
                            node.file_hash,
                            node.language,
                            json.dumps(meta),
                            emb_blob,
                        )
                    )
                    fts_rows.append(
                        (
                            node.node_id,
                            node.repo_id,
                            _expand_for_fts(node.symbol_name),
                            _expand_for_fts(node.qualified_name),
                            node.file_path,
                            _expand_for_fts(node.enriched_text or node.code_text),
                        )
                    )
                    vec_entries.append(
                        (node.node_id, node.node_type.value, node.language.lower(), node.file_path)
                    )
                    vec_list.append(emb)

                cur.executemany(
                    """
                    INSERT INTO code_nodes (
                        node_id, repo_id, node_type, symbol_name, qualified_name,
                        file_path, start_line, end_line, parent_symbol, docstring,
                        code_text, enriched_text, file_hash, language, metadata, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(node_id) DO UPDATE SET
                        repo_id = excluded.repo_id,
                        node_type = excluded.node_type,
                        symbol_name = excluded.symbol_name,
                        qualified_name = excluded.qualified_name,
                        file_path = excluded.file_path,
                        start_line = excluded.start_line,
                        end_line = excluded.end_line,
                        parent_symbol = excluded.parent_symbol,
                        docstring = excluded.docstring,
                        code_text = excluded.code_text,
                        enriched_text = excluded.enriched_text,
                        file_hash = excluded.file_hash,
                        language = excluded.language,
                        metadata = excluded.metadata,
                        embedding = excluded.embedding
                    """,
                    node_rows,
                )
                cur.executemany(
                    """
                    INSERT INTO code_nodes_fts (
                        node_id, repo_id, symbol_name, qualified_name, file_path, enriched_text
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    fts_rows,
                )
                self.vector_index.upsert(
                    repo_id=repo_id,
                    entries=vec_entries,
                    embeddings=np.asarray(vec_list, dtype=np.float32),
                )
                if persist_index:
                    self.vector_index.save_repo(repo_id)

            self._conn.commit()

    def flush_index(self, repo_id: str | None = None) -> None:
        with self._lock:
            targets = [repo_id] if repo_id else list(self._hydrated_repos)
            for rid in targets:
                self.vector_index.save_repo(rid)

    def _ensure_vector_index_hydrated(self, repo_id: str) -> None:
        if repo_id in self._hydrated_repos:
            return
        idx = self.vector_index.get_or_create(repo_id)
        db_count = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM code_nodes WHERE repo_id = ? AND embedding IS NOT NULL",
                (repo_id,),
            ).fetchone()[0]
        )
        if idx.active_count != db_count:
            # Rebuild index from lightweight projection (no code_text/metadata/enriched_text fetched)
            self.vector_index.delete_repo(repo_id)
            if db_count > 0:
                rows = self._conn.execute(
                    """
                    SELECT node_id, node_type, language, file_path, embedding
                    FROM code_nodes
                    WHERE repo_id = ? AND embedding IS NOT NULL
                    """,
                    (repo_id,),
                ).fetchall()
                entries = [
                    (r["node_id"], r["node_type"], (r["language"] or "").lower(), r["file_path"])
                    for r in rows
                ]
                vecs = np.vstack(
                    [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
                )
                self.vector_index.upsert(repo_id, entries, vecs)
        self._hydrated_repos.add(repo_id)

    def upsert_commits(self, commits: list[CommitRecord], repo_id: str = "default") -> None:
        if not commits:
            return
        with self._lock:
            cur = self._conn.cursor()
            cur.executemany(
                """
                INSERT INTO commits (
                    repo_id, commit_hash, short_hash, author, committed_date,
                    message, changed_files, hunks, modified_node_ids
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repo_id, commit_hash) DO UPDATE SET
                    short_hash = excluded.short_hash,
                    author = excluded.author,
                    committed_date = excluded.committed_date,
                    message = excluded.message,
                    changed_files = excluded.changed_files,
                    hunks = excluded.hunks,
                    modified_node_ids = excluded.modified_node_ids
                """,
                [
                    (
                        repo_id,
                        c.commit_hash,
                        c.short_hash,
                        c.author,
                        c.timestamp,
                        c.message,
                        json.dumps(c.changed_files),
                        json.dumps([h.model_dump() for h in c.hunks]),
                        json.dumps(c.modified_node_ids),
                    )
                    for c in commits
                ],
            )
            self._conn.commit()

    def _row_to_node(self, row: sqlite3.Row) -> CodeNode:
        meta = json.loads(row["metadata"] or "{}")
        return CodeNode(
            node_id=row["node_id"],
            repo_id=row["repo_id"],
            node_type=NodeType(row["node_type"]),
            symbol_name=row["symbol_name"],
            qualified_name=row["qualified_name"],
            file_path=row["file_path"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            parent_symbol=row["parent_symbol"],
            docstring=row["docstring"],
            code_text=row["code_text"],
            enriched_text=row["enriched_text"],
            file_hash=row["file_hash"],
            language=row["language"],
            decorators=meta.get("decorators", []),
            imports=meta.get("imports", []),
            calls=meta.get("calls", []),
            bases=meta.get("bases", []),
            metadata=meta,
        )

    def _row_to_chunk(self, row: sqlite3.Row, score: float, source: str) -> RetrievedChunk:
        return RetrievedChunk(
            node_id=row["node_id"],
            repo_id=row["repo_id"],
            node_type=NodeType(row["node_type"]),
            symbol_name=row["symbol_name"],
            qualified_name=row["qualified_name"],
            file_path=row["file_path"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            language=row["language"],
            docstring=row["docstring"],
            code_text=row["code_text"],
            enriched_text=row["enriched_text"],
            score=float(score),
            sources=[source],
        )

    def get_code_nodes(
        self,
        repo_id: str = "default",
        exclude_commits: bool = False,
    ) -> list[CodeNode]:
        with self._lock:
            sql = "SELECT * FROM code_nodes WHERE repo_id = ?"
            params: list[Any] = [repo_id]
            if exclude_commits:
                sql += " AND node_type != ?"
                params.append(NodeType.COMMIT.value)
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_node(r) for r in rows]

    def get_nodes_by_ids(
        self,
        node_ids: list[str],
        repo_id: str = "default",
    ) -> list[CodeNode]:
        if not node_ids:
            return []
        with self._lock:
            by_id: dict[str, CodeNode] = {}
            for start in range(0, len(node_ids), 500):
                batch = node_ids[start : start + 500]
                ph = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT * FROM code_nodes WHERE node_id IN ({ph})",
                    batch,
                ).fetchall()
                for r in rows:
                    if r["repo_id"] == repo_id:
                        by_id[r["node_id"]] = self._row_to_node(r)
            return [by_id[nid] for nid in node_ids if nid in by_id]

    def get_commits(self, repo_id: str = "default", limit: int = 20) -> list[CommitRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM commits WHERE repo_id = ? ORDER BY committed_date DESC LIMIT ?",
                (repo_id, limit),
            ).fetchall()
            return [
                CommitRecord(
                    commit_hash=r["commit_hash"],
                    short_hash=r["short_hash"],
                    author=r["author"],
                    timestamp=r["committed_date"],
                    message=r["message"],
                    changed_files=json.loads(r["changed_files"]),
                    hunks=json.loads(r["hunks"]),
                    modified_node_ids=json.loads(r["modified_node_ids"]),
                )
                for r in rows
            ]

    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]:
        with self._lock:
            self._ensure_vector_index_hydrated(repo_id)
            hits = self.vector_index.search(
                repo_id=repo_id,
                query_embedding=query_embedding,
                top_k=top_k,
                node_types=node_types,
                languages=languages,
                file_prefix=file_prefix,
            )
            if not hits:
                return []
            hit_ids = [nid for nid, _ in hits]
            ph = ",".join("?" for _ in hit_ids)
            rows = self._conn.execute(
                f"SELECT * FROM code_nodes WHERE node_id IN ({ph})",
                hit_ids,
            ).fetchall()
            row_by_id = {r["node_id"]: r for r in rows if r["repo_id"] == repo_id}

        results: list[RetrievedChunk] = []
        for nid, score in hits:
            row = row_by_id.get(nid)
            if row is not None:
                results.append(self._row_to_chunk(row, score, "dense"))
        return results

    def search_dense_bruteforce(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        repo_id: str = "default",
        node_types: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Legacy full-table scan reference for scale benchmarking and ANN recall comparison."""
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_vec = q_vec / q_norm

        with self._lock:
            sql = "SELECT * FROM code_nodes WHERE repo_id = ? AND embedding IS NOT NULL"
            params: list[Any] = [repo_id]
            if node_types:
                ph = ",".join("?" for _ in node_types)
                sql += f" AND node_type IN ({ph})"
                params.extend(node_types)
            rows = self._conn.execute(sql, params).fetchall()

        if not rows:
            return []
        vecs = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        vecs = vecs / norms
        sims = vecs @ q_vec

        k = min(top_k, len(rows))
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return [self._row_to_chunk(rows[int(i)], float(sims[int(i)]), "dense") for i in top_idx]

    @staticmethod
    def _append_sql_filters(
        sql: str,
        params: list[Any],
        alias: str,
        node_types: list[str] | None,
        languages: list[str] | None,
        file_prefix: str | None,
    ) -> str:
        if node_types:
            ph = ",".join("?" for _ in node_types)
            sql += f" AND {alias}.node_type IN ({ph})"
            params.extend(node_types)
        if languages:
            ph = ",".join("?" for _ in languages)
            sql += f" AND lower({alias}.language) IN ({ph})"
            params.extend(language.lower() for language in languages)
        if file_prefix:
            sql += f" AND {alias}.file_path LIKE ?"
            params.append(f"{file_prefix}%")
        return sql

    def search_bm25(
        self,
        query: str,
        top_k: int = 25,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]:
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []
        with self._lock:
            sql = """
                SELECT n.*, -bm25(code_nodes_fts, 4.0, 3.0, 2.0, 1.0) AS rank_score
                FROM code_nodes_fts f
                JOIN code_nodes n ON n.node_id = f.node_id
                WHERE code_nodes_fts MATCH ? AND f.repo_id = ? AND n.repo_id = ?
            """
            params: list[Any] = [fts_query, repo_id, repo_id]
            sql = self._append_sql_filters(sql, params, "n", node_types, languages, file_prefix)
            sql += " ORDER BY rank_score DESC LIMIT ?"
            params.append(top_k)
            rows = self._conn.execute(sql, params).fetchall()

        return [self._row_to_chunk(r, float(r["rank_score"]), "bm25") for r in rows]

    def search_exact_symbol(
        self,
        symbol_query: str,
        top_k: int = 10,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]:
        tokens = [t for t in FTS_TOKEN_RE.findall(symbol_query) if len(t) >= 2]
        if not tokens:
            return []
        with self._lock:
            results: list[RetrievedChunk] = []
            seen: set[str] = set()
            for tok in tokens:
                sql = """
                    SELECT * FROM code_nodes n
                    WHERE n.repo_id = ? AND (
                        lower(n.symbol_name) = lower(?)
                        OR lower(n.qualified_name) LIKE lower(?)
                    )
                """
                params: list[Any] = [repo_id, tok, f"%{tok}%"]
                sql = self._append_sql_filters(sql, params, "n", node_types, languages, file_prefix)
                sql += " LIMIT ?"
                params.append(top_k)
                rows = self._conn.execute(sql, params).fetchall()
                for r in rows:
                    if r["node_id"] in seen:
                        continue
                    seen.add(r["node_id"])
                    exact = r["symbol_name"].lower() == tok.lower()
                    score = 1.0 if exact else 0.75
                    results.append(self._row_to_chunk(r, score, "exact_symbol"))
            results.sort(key=lambda c: c.score, reverse=True)
            return results[:top_k]

    def get_stats(self, repo_id: str = "default") -> dict[str, Any]:
        with self._lock:
            node_counts = self._conn.execute(
                """
                SELECT node_type, COUNT(*) AS cnt
                FROM code_nodes WHERE repo_id = ?
                GROUP BY node_type
                """,
                (repo_id,),
            ).fetchall()
            lang_counts = self._conn.execute(
                """
                SELECT language, COUNT(*) AS cnt
                FROM code_nodes WHERE repo_id = ? AND node_type != 'commit'
                GROUP BY language
                """,
                (repo_id,),
            ).fetchall()
            file_count = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM file_hashes WHERE repo_id = ?",
                (repo_id,),
            ).fetchone()["cnt"]
            commit_count = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM commits WHERE repo_id = ?",
                (repo_id,),
            ).fetchone()["cnt"]
            return {
                "backend": "sqlite",
                "vector_index": "ivf_flat",
                "schema_version": self.schema_version(),
                "repo_id": repo_id,
                "indexed_files": file_count,
                "commits": commit_count,
                "nodes_by_type": {r["node_type"]: r["cnt"] for r in node_counts},
                "nodes_by_language": {r["language"]: r["cnt"] for r in lang_counts},
            }

    def close(self) -> None:
        with self._lock:
            for repo_id in list(self._hydrated_repos):
                self.vector_index.save_repo(repo_id)
            self._conn.close()
