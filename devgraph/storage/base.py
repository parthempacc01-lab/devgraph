"""Abstract storage interface for hybrid vector + lexical code retrieval."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from devgraph.models import CodeNode, CommitRecord, RegisteredRepo, RetrievedChunk


class BaseHybridStore(ABC):
    """Unified interface implemented by PostgresHybridStore and SQLiteHybridStore."""

    @abstractmethod
    def initialize(self) -> None: ...

    @abstractmethod
    def ping(self) -> bool: ...

    @abstractmethod
    def register_repo(self, repo: RegisteredRepo) -> RegisteredRepo: ...

    @abstractmethod
    def get_repo(self, repo_id: str) -> RegisteredRepo | None: ...

    @abstractmethod
    def list_repos(self) -> list[RegisteredRepo]: ...

    @abstractmethod
    def delete_repo(self, repo_id: str) -> bool: ...

    @abstractmethod
    def get_file_hashes(self, repo_id: str = "default") -> dict[str, str]: ...

    @abstractmethod
    def upsert_file_hashes(
        self,
        hashes: dict[str, str],
        deleted_files: list[str] | None = None,
        repo_id: str = "default",
    ) -> None: ...

    @abstractmethod
    def delete_files(self, file_paths: list[str], repo_id: str = "default") -> None: ...

    @abstractmethod
    def upsert_nodes(self, nodes: list[CodeNode], embeddings: list[list[float]]) -> None: ...

    @abstractmethod
    def upsert_commits(self, commits: list[CommitRecord], repo_id: str = "default") -> None: ...

    @abstractmethod
    def get_code_nodes(
        self,
        repo_id: str = "default",
        exclude_commits: bool = False,
    ) -> list[CodeNode]: ...

    @abstractmethod
    def get_nodes_by_ids(
        self,
        node_ids: list[str],
        repo_id: str = "default",
    ) -> list[CodeNode]: ...

    @abstractmethod
    def get_commits(self, repo_id: str = "default", limit: int = 20) -> list[CommitRecord]: ...

    @abstractmethod
    def search_dense(
        self,
        query_embedding: list[float],
        top_k: int = 25,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]: ...

    @abstractmethod
    def search_bm25(
        self,
        query: str,
        top_k: int = 25,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]: ...

    @abstractmethod
    def search_exact_symbol(
        self,
        symbol_query: str,
        top_k: int = 10,
        repo_id: str = "default",
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[RetrievedChunk]: ...

    @abstractmethod
    def get_stats(self, repo_id: str = "default") -> dict[str, Any]: ...

    @abstractmethod
    def close(self) -> None: ...
