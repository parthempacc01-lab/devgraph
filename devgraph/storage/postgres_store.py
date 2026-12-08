"""PostgreSQL (pgvector HNSW + tsvector/pg_trgm BM25) hybrid store."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from devgraph.models import CodeNode, CommitRecord, NodeType, RegisteredRepo, RetrievedChunk
from devgraph.storage.base import BaseHybridStore
from devgraph.storage.migrations import apply_postgres_migrations

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class PostgresHybridStore(BaseHybridStore):
    """Recommended production PostgreSQL store using pgvector HNSW and tsvector/pg_trgm."""

    def __init__(self, dsn: str, hnsw_ef_search: int = 64) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self._psycopg = psycopg
        self._register_vector = register_vector
        self.dsn = dsn
        self.hnsw_ef_search = hnsw_ef_search
        self._conn = self._psycopg.connect(self.dsn)
        self.initialize()
        self._register_vector(self._conn)

    def initialize(self) -> None:
        apply_postgres_migrations(self._conn)

    def ping(self) -> bool:
        try:
            with self._conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return True
        except Exception:
            return False

    def register_repo(self, repo: RegisteredRepo) -> RegisteredRepo:
        now = repo.created_at or datetime.now(timezone.utc).isoformat()
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO repos (repo_id, name, root_path, created_at, last_ingested_at, status, stats_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (repo_id) DO UPDATE SET
                    name = EXCLUDED.name,
                    root_path = EXCLUDED.root_path,
                    last_ingested_at = COALESCE(EXCLUDED.last_ingested_at, repos.last_ingested_at),
                    status = EXCLUDED.status,
                    stats_json = EXCLUDED.stats_json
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
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT repo_id, name, root_path, created_at, last_ingested_at, status, stats_json FROM repos WHERE repo_id = %s",
                (repo_id,),
            )
            r = cur.fetchone()
            if r is None:
                return None
            return RegisteredRepo(
                repo_id=r[0],
                name=r[1],
                root_path=r[2],
                created_at=r[3],
                last_ingested_at=r[4],
                status=r[5],
                stats=r[6] or {},
            )

    def list_repos(self) -> list[RegisteredRepo]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT repo_id, name, root_path, created_at, last_ingested_at, status, stats_json FROM repos ORDER BY created_at DESC"
            )
            return [
                RegisteredRepo(
                    repo_id=r[0],
                    name=r[1],
                    root_path=r[2],
                    created_at=r[3],
                    last_ingested_at=r[4],
                    status=r[5],
                    stats=r[6] or {},
                )
                for r in cur.fetchall()
            ]

    def delete_repo(self, repo_id: str) -> bool:
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM code_nodes WHERE repo_id = %s", (repo_id,))
            c1 = cur.rowcount
            cur.execute("DELETE FROM file_hashes WHERE repo_id = %s", (repo_id,))
            cur.execute("DELETE FROM commits WHERE repo_id = %s", (repo_id,))
            cur.execute("DELETE FROM repos WHERE repo_id = %s", (repo_id,))
            c2 = cur.rowcount
        self._conn.commit()
        return (c1 + c2) > 0

    def get_file_hashes(self, repo_id: str = "default") -> dict[str, str]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT file_path, file_hash FROM file_hashes WHERE repo_id = %s",
                (repo_id,),
            )
            return {row[0]: row[1] for row in cur.fetchall()}

    def upsert_file_hashes(
        self,
        hashes: dict[str, str],
        deleted_files: list[str] | None = None,
        repo_id: str = "default",
    ) -> None:
        with self._conn.cursor() as cur:
            if deleted_files:
                cur.execute(
                    "DELETE FROM file_hashes WHERE repo_id = %s AND file_path = ANY(%s)",
                    (repo_id, deleted_files),
                )
            if hashes:
                cur.executemany(
                    """
                    INSERT INTO file_hashes (repo_id, file_path, file_hash)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (repo_id, file_path) DO UPDATE
                    SET file_hash = EXCLUDED.file_hash, updated_at = NOW()
                    """,
                    [(repo_id, fp, fh) for fp, fh in hashes.items()],
                )
        self._conn.commit()

    def delete_files(self, file_paths: list[str], repo_id: str = "default") -> None:
        if not file_paths:
            return
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM code_nodes WHERE repo_id = %s AND file_path = ANY(%s)",
                (repo_id, file_paths),
            )
        self._conn.commit()

    def upsert_nodes(self, nodes: list[CodeNode], embeddings: list[list[float]]) -> None:
        if not nodes:
            return
        rows = []
        for node, emb in zip(nodes, embeddings, strict=True):
            meta = dict(node.metadata)
            meta.update(
                {
                    "decorators": node.decorators,
                    "imports": node.imports,
                    "calls": node.calls,
                    "bases": node.bases,
                }
            )
            rows.append(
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
                    emb,
                )
            )
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO code_nodes (
                    node_id, repo_id, node_type, symbol_name, qualified_name,
                    file_path, start_line, end_line, parent_symbol, docstring,
                    code_text, enriched_text, file_hash, language, metadata, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (node_id) DO UPDATE SET
                    repo_id = EXCLUDED.repo_id,
                    node_type = EXCLUDED.node_type,
                    symbol_name = EXCLUDED.symbol_name,
                    qualified_name = EXCLUDED.qualified_name,
                    file_path = EXCLUDED.file_path,
                    start_line = EXCLUDED.start_line,
                    end_line = EXCLUDED.end_line,
                    parent_symbol = EXCLUDED.parent_symbol,
                    docstring = EXCLUDED.docstring,
                    code_text = EXCLUDED.code_text,
                    enriched_text = EXCLUDED.enriched_text,
                    file_hash = EXCLUDED.file_hash,
                    language = EXCLUDED.language,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding
                """,
                rows,
            )
        self._conn.commit()

    def upsert_commits(self, commits: list[CommitRecord], repo_id: str = "default") -> None:
        if not commits:
            return
        rows = [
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
        ]
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO commits (
                    repo_id, commit_hash, short_hash, author, committed_date,
                    message, changed_files, hunks, modified_node_ids
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb)
                ON CONFLICT (repo_id, commit_hash) DO UPDATE SET
                    short_hash = EXCLUDED.short_hash,
                    author = EXCLUDED.author,
                    committed_date = EXCLUDED.committed_date,
                    message = EXCLUDED.message,
                    changed_files = EXCLUDED.changed_files,
                    hunks = EXCLUDED.hunks,
                    modified_node_ids = EXCLUDED.modified_node_ids
                """,
                rows,
            )
        self._conn.commit()

    def _tuple_to_node(self, row: tuple[Any, ...]) -> CodeNode:
        meta = row[14] or {}
        return CodeNode(
            node_id=row[0],
            repo_id=row[1],
            node_type=NodeType(row[2]),
            symbol_name=row[3],
            qualified_name=row[4],
            file_path=row[5],
            start_line=row[6],
            end_line=row[7],
            parent_symbol=row[8],
            docstring=row[9],
            code_text=row[10],
            enriched_text=row[11],
            file_hash=row[12],
            language=row[13],
            decorators=meta.get("decorators", []),
            imports=meta.get("imports", []),
            calls=meta.get("calls", []),
            bases=meta.get("bases", []),
            metadata=meta,
        )

    def _tuple_to_chunk(self, row: tuple[Any, ...], score: float, source: str) -> RetrievedChunk:
        return RetrievedChunk(
            node_id=row[0],
            repo_id=row[1],
            node_type=NodeType(row[2]),
            symbol_name=row[3],
            qualified_name=row[4],
            file_path=row[5],
            start_line=row[6],
            end_line=row[7],
            language=row[13],
            docstring=row[9],
            code_text=row[10],
            enriched_text=row[11],
            score=float(score),
            sources=[source],
        )

    _COLS = """
        node_id, repo_id, node_type, symbol_name, qualified_name,
        file_path, start_line, end_line, parent_symbol, docstring,
        code_text, enriched_text, file_hash, language, metadata
    """

    def get_code_nodes(
        self,
        repo_id: str = "default",
        exclude_commits: bool = False,
    ) -> list[CodeNode]:
        sql = f"SELECT {self._COLS} FROM code_nodes WHERE repo_id = %s"
        params: list[Any] = [repo_id]
        if exclude_commits:
            sql += " AND node_type != %s"
            params.append(NodeType.COMMIT.value)
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            return [self._tuple_to_node(r) for r in cur.fetchall()]

    def get_nodes_by_ids(
        self,
        node_ids: list[str],
        repo_id: str = "default",
    ) -> list[CodeNode]:
        if not node_ids:
            return []
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT {self._COLS} FROM code_nodes WHERE repo_id = %s AND node_id = ANY(%s)",
                (repo_id, node_ids),
            )
            by_id = {r[0]: self._tuple_to_node(r) for r in cur.fetchall()}
            return [by_id[nid] for nid in node_ids if nid in by_id]

    def get_commits(self, repo_id: str = "default", limit: int = 20) -> list[CommitRecord]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT commit_hash, short_hash, author, committed_date, message,
                       changed_files, hunks, modified_node_ids
                FROM commits WHERE repo_id = %s
                ORDER BY committed_date DESC LIMIT %s
                """,
                (repo_id, limit),
            )
            return [
                CommitRecord(
                    commit_hash=r[0],
                    short_hash=r[1],
                    author=r[2],
                    timestamp=r[3],
                    message=r[4],
                    changed_files=r[5],
                    hunks=r[6],
                    modified_node_ids=r[7],
                )
                for r in cur.fetchall()
            ]

    @staticmethod
    def _append_pg_filters(
        sql: str,
        params: list[Any],
        node_types: list[str] | None,
        languages: list[str] | None,
        file_prefix: str | None,
    ) -> str:
        if node_types:
            sql += " AND node_type = ANY(%s)"
            params.append(node_types)
        if languages:
            sql += " AND lower(language) = ANY(%s)"
            params.append([language.lower() for language in languages])
        if file_prefix:
            sql += " AND file_path LIKE %s"
            params.append(f"{file_prefix}%")
        return sql

    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]:
        sql = f"""
            SELECT {self._COLS}, 1 - (embedding <=> %s::vector) AS similarity
            FROM code_nodes
            WHERE repo_id = %s AND embedding IS NOT NULL
        """
        params: list[Any] = [query_embedding, repo_id]
        sql = self._append_pg_filters(sql, params, node_types, languages, file_prefix)
        sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([query_embedding, top_k])

        with self._conn.cursor() as cur:
            cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.hnsw_ef_search)}")
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._tuple_to_chunk(r, float(r[-1]), "dense") for r in rows]

    def search_bm25(
        self,
        query: str,
        top_k: int = 25,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]:
        sql = f"""
            SELECT {self._COLS},
                   (ts_rank_cd(fts, websearch_to_tsquery('english', %s))
                    + similarity(symbol_name, %s) * 0.5) AS rank_score
            FROM code_nodes
            WHERE repo_id = %s
              AND (fts @@ websearch_to_tsquery('english', %s) OR symbol_name %% %s)
        """
        params: list[Any] = [query, query, repo_id, query, query]
        sql = self._append_pg_filters(sql, params, node_types, languages, file_prefix)
        sql += " ORDER BY rank_score DESC LIMIT %s"
        params.append(top_k)

        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._tuple_to_chunk(r, float(r[-1]), "bm25") for r in rows]

    def search_exact_symbol(
        self,
        symbol_query: str,
        top_k: int = 10,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]:
        tokens = [t for t in TOKEN_RE.findall(symbol_query) if len(t) >= 2]
        if not tokens:
            return []
        sql = f"""
            SELECT {self._COLS}
            FROM code_nodes
            WHERE repo_id = %s AND lower(symbol_name) = ANY(%s)
        """
        params: list[Any] = [repo_id, [t.lower() for t in tokens]]
        sql = self._append_pg_filters(sql, params, node_types, languages, file_prefix)
        sql += " LIMIT %s"
        params.append(top_k)
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._tuple_to_chunk(r, 1.0, "exact_symbol") for r in rows]

    def get_stats(self, repo_id: str = "default") -> dict[str, Any]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT node_type, COUNT(*) FROM code_nodes WHERE repo_id = %s GROUP BY node_type",
                (repo_id,),
            )
            nodes_by_type = {r[0]: r[1] for r in cur.fetchall()}
            cur.execute(
                "SELECT language, COUNT(*) FROM code_nodes WHERE repo_id = %s AND node_type != 'commit' GROUP BY language",
                (repo_id,),
            )
            nodes_by_language = {r[0]: r[1] for r in cur.fetchall()}
            cur.execute("SELECT COUNT(*) FROM file_hashes WHERE repo_id = %s", (repo_id,))
            file_row = cur.fetchone()
            file_count = file_row[0] if file_row else 0
            cur.execute("SELECT COUNT(*) FROM commits WHERE repo_id = %s", (repo_id,))
            commit_row = cur.fetchone()
            commit_count = commit_row[0] if commit_row else 0
        return {
            "backend": "postgres",
            "vector_index": "pgvector_hnsw",
            "repo_id": repo_id,
            "indexed_files": file_count,
            "commits": commit_count,
            "nodes_by_type": nodes_by_type,
            "nodes_by_language": nodes_by_language,
        }

    def close(self) -> None:
        self._conn.close()
