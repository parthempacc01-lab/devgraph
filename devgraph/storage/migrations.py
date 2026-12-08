"""Versioned forward database migrations for SQLite and PostgreSQL storage backends."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sqlite_sql: str
    postgres_sql: str


MIGRATIONS: list[Migration] = [
    Migration(
        version=1,
        name="initial_code_nodes_fts_hashes_commits",
        sqlite_sql="""
            CREATE TABLE IF NOT EXISTS code_nodes (
                node_id TEXT PRIMARY KEY,
                repo_id TEXT NOT NULL DEFAULT 'default',
                node_type TEXT NOT NULL,
                symbol_name TEXT NOT NULL,
                qualified_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                parent_symbol TEXT,
                docstring TEXT,
                code_text TEXT NOT NULL,
                enriched_text TEXT NOT NULL DEFAULT '',
                file_hash TEXT NOT NULL DEFAULT '',
                language TEXT NOT NULL DEFAULT 'python',
                metadata TEXT NOT NULL DEFAULT '{}',
                embedding BLOB
            );

            CREATE INDEX IF NOT EXISTS idx_sq_nodes_repo ON code_nodes (repo_id);
            CREATE INDEX IF NOT EXISTS idx_sq_nodes_file ON code_nodes (repo_id, file_path);
            CREATE INDEX IF NOT EXISTS idx_sq_nodes_sym ON code_nodes (symbol_name);

            CREATE VIRTUAL TABLE IF NOT EXISTS code_nodes_fts USING fts5(
                node_id UNINDEXED,
                repo_id UNINDEXED,
                symbol_name,
                qualified_name,
                file_path,
                enriched_text,
                tokenize = "unicode61 tokenchars '_'"
            );

            CREATE TABLE IF NOT EXISTS file_hashes (
                repo_id TEXT NOT NULL DEFAULT 'default',
                file_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                PRIMARY KEY (repo_id, file_path)
            );

            CREATE TABLE IF NOT EXISTS commits (
                repo_id TEXT NOT NULL DEFAULT 'default',
                commit_hash TEXT NOT NULL,
                short_hash TEXT NOT NULL,
                author TEXT NOT NULL,
                committed_date TEXT NOT NULL,
                message TEXT NOT NULL,
                changed_files TEXT NOT NULL DEFAULT '[]',
                hunks TEXT NOT NULL DEFAULT '[]',
                modified_node_ids TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (repo_id, commit_hash)
            );
        """,
        postgres_sql="""
            CREATE EXTENSION IF NOT EXISTS vector;
            CREATE EXTENSION IF NOT EXISTS pg_trgm;

            CREATE TABLE IF NOT EXISTS code_nodes (
                node_id TEXT PRIMARY KEY,
                repo_id TEXT NOT NULL DEFAULT 'default',
                node_type TEXT NOT NULL,
                symbol_name TEXT NOT NULL,
                qualified_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                parent_symbol TEXT,
                docstring TEXT,
                code_text TEXT NOT NULL,
                enriched_text TEXT NOT NULL DEFAULT '',
                file_hash TEXT NOT NULL DEFAULT '',
                language TEXT NOT NULL DEFAULT 'python',
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                embedding vector(384),
                fts tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', coalesce(symbol_name, '')), 'A') ||
                    setweight(to_tsvector('english', coalesce(qualified_name, '')), 'A') ||
                    setweight(to_tsvector('english', coalesce(file_path, '')), 'B') ||
                    setweight(to_tsvector('english', coalesce(enriched_text, '')), 'C')
                ) STORED
            );

            CREATE INDEX IF NOT EXISTS idx_code_nodes_repo ON code_nodes (repo_id);
            CREATE INDEX IF NOT EXISTS idx_code_nodes_file ON code_nodes (repo_id, file_path);
            CREATE INDEX IF NOT EXISTS idx_code_nodes_symbol ON code_nodes (symbol_name);
            CREATE INDEX IF NOT EXISTS idx_code_nodes_symbol_trgm ON code_nodes USING GIN (symbol_name gin_trgm_ops);
            CREATE INDEX IF NOT EXISTS idx_code_nodes_fts ON code_nodes USING GIN (fts);
            CREATE INDEX IF NOT EXISTS idx_code_nodes_embedding_hnsw
                ON code_nodes USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);

            CREATE TABLE IF NOT EXISTS file_hashes (
                repo_id TEXT NOT NULL DEFAULT 'default',
                file_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (repo_id, file_path)
            );

            CREATE TABLE IF NOT EXISTS commits (
                repo_id TEXT NOT NULL DEFAULT 'default',
                commit_hash TEXT NOT NULL,
                short_hash TEXT NOT NULL,
                author TEXT NOT NULL,
                committed_date TEXT NOT NULL,
                message TEXT NOT NULL,
                changed_files JSONB NOT NULL DEFAULT '[]'::jsonb,
                hunks JSONB NOT NULL DEFAULT '[]'::jsonb,
                modified_node_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
                PRIMARY KEY (repo_id, commit_hash)
            );

            CREATE INDEX IF NOT EXISTS idx_commits_date ON commits (repo_id, committed_date DESC);
        """,
    ),
    Migration(
        version=2,
        name="add_repos_registry_and_language_indexes",
        sqlite_sql="""
            CREATE TABLE IF NOT EXISTS repos (
                repo_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                root_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_ingested_at TEXT,
                status TEXT NOT NULL DEFAULT 'registered',
                stats_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_sq_nodes_repo_lang
                ON code_nodes (repo_id, language, node_type);
        """,
        postgres_sql="""
            CREATE TABLE IF NOT EXISTS repos (
                repo_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                root_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_ingested_at TEXT,
                status TEXT NOT NULL DEFAULT 'registered',
                stats_json JSONB NOT NULL DEFAULT '{}'::jsonb
            );
            CREATE INDEX IF NOT EXISTS idx_code_nodes_repo_lang
                ON code_nodes (repo_id, language, node_type);
        """,
    ),
]


def apply_sqlite_migrations(conn: sqlite3.Connection) -> list[int]:
    """Apply pending SQLite migrations and return list of newly applied versions."""
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )
    applied = {
        int(r[0])
        for r in cur.execute("SELECT version FROM schema_migrations").fetchall()
    }
    newly_applied: list[int] = []
    for mig in MIGRATIONS:
        if mig.version in applied:
            continue
        cur.executescript(mig.sqlite_sql)
        cur.execute(
            "INSERT INTO schema_migrations (version, name) VALUES (?, ?)",
            (mig.version, mig.name),
        )
        newly_applied.append(mig.version)
        logger.info("Applied SQLite migration v%d: %s", mig.version, mig.name)
    conn.commit()
    return newly_applied


def apply_postgres_migrations(conn: Any) -> list[int]:
    """Apply pending PostgreSQL migrations and return list of newly applied versions."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        cur.execute("SELECT version FROM schema_migrations")
        applied = {int(r[0]) for r in cur.fetchall()}

        newly_applied: list[int] = []
        for mig in MIGRATIONS:
            if mig.version in applied:
                continue
            cur.execute(mig.postgres_sql)
            cur.execute(
                "INSERT INTO schema_migrations (version, name) VALUES (%s, %s)",
                (mig.version, mig.name),
            )
            newly_applied.append(mig.version)
            logger.info("Applied Postgres migration v%d: %s", mig.version, mig.name)
    conn.commit()
    return newly_applied


def get_sqlite_schema_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(row[0]) if row else 0
