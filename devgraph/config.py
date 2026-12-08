"""Application configuration with local-first defaults and secret-file support."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _read_secret_file(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        if path.exists() and path.is_file():
            return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return ""


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables, .env, or Docker secret files."""

    model_config = SettingsConfigDict(
        env_prefix="DEVGRAPH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    storage_backend: Literal["sqlite", "postgres"] = "sqlite"
    sqlite_path: Path = Path(".devgraph_data/devgraph.db")
    graph_path: Path = Path(".devgraph_data/code_graph.json")

    postgres_dsn: str = ""
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "devgraph"
    postgres_db: str = "devgraph"
    postgres_password: str = ""
    postgres_password_file: Path | None = None
    hnsw_ef_search: int = Field(default=64, ge=1)

    redis_url: str = "redis://localhost:6379/0"

    embedding_backend: Literal["local_hash", "bge"] = "local_hash"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    reranker_backend: Literal["heuristic", "onnx_int8"] = "heuristic"
    reranker_onnx_path: Path = Path(".devgraph_data/models/bge-reranker-base-int8/model_quantized.onnx")
    reranker_tokenizer_path: Path = Path(".devgraph_data/models/bge-reranker-base-int8")

    llm_backend: Literal["extractive", "ollama"] = "extractive"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b"

    rrf_k: int = Field(default=60, ge=1)
    dense_top_k: int = Field(default=25, ge=1)
    bm25_top_k: int = Field(default=25, ge=1)
    rerank_candidates: int = Field(default=20, ge=1)
    final_top_k: int = Field(default=5, ge=1)
    max_context_tokens: int = Field(default=3500, ge=256)
    git_max_commits: int = Field(default=500, ge=1)

    # Security & API hardening
    auth_enabled: bool = True
    api_keys: str = ""
    api_keys_file: Path | None = None
    allowed_repo_roots: list[Path] = Field(default_factory=list)
    github_clone_root: Path = Path(".devgraph_data/repos")
    max_request_bytes: int = Field(default=1_048_576, ge=1024)
    rate_limit_requests: int = Field(default=120, ge=0)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"]
    )
    allow_insecure_remote: bool = False

    # Observability
    log_format: Literal["json", "text"] = "json"
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _resolve_secrets(self) -> "Settings":
        if not self.postgres_password and self.postgres_password_file is not None:
            self.postgres_password = _read_secret_file(self.postgres_password_file)
        if not self.postgres_dsn and self.postgres_password:
            pw = quote_plus(self.postgres_password)
            self.postgres_dsn = (
                f"postgresql://{self.postgres_user}:{pw}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
            )
        if not self.api_keys and self.api_keys_file is not None:
            self.api_keys = _read_secret_file(self.api_keys_file)
        return self
