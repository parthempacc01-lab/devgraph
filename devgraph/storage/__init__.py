"""Storage layer: PostgreSQL (pgvector + tsvector), SQLite fallback, and NetworkX graph."""

from devgraph.config import Settings
from devgraph.storage.base import BaseHybridStore
from devgraph.storage.graph_store import CodeGraphStore
from devgraph.storage.postgres_store import PostgresHybridStore
from devgraph.storage.sqlite_store import SQLiteHybridStore


def create_hybrid_store(settings: Settings) -> BaseHybridStore:
    if settings.storage_backend == "postgres":
        return PostgresHybridStore(
            dsn=settings.postgres_dsn,
            hnsw_ef_search=settings.hnsw_ef_search,
        )
    return SQLiteHybridStore(
        db_path=settings.sqlite_path,
        embedding_dim=settings.embedding_dim,
    )


__all__ = [
    "BaseHybridStore",
    "CodeGraphStore",
    "PostgresHybridStore",
    "SQLiteHybridStore",
    "create_hybrid_store",
]
