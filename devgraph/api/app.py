"""FastAPI REST & SSE API for DevGraph repository registration, ingestion, and GraphRAG retrieval."""

from __future__ import annotations

import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from git import GitCommandError, Repo
from pydantic import BaseModel, Field

from devgraph.api.deps import DevGraphRuntime, create_runtime
from devgraph.api.security import (
    MaxBodySizeMiddleware,
    SecurityAndCorrelationMiddleware,
    SlidingWindowRateLimitMiddleware,
    authorize_request,
    parse_api_keys,
    validate_repo_id,
    validate_repo_path,
)
from devgraph.config import Settings
from devgraph.models import IngestionStats, QueryResponse, RegisteredRepo, SearchFilters
from devgraph.observability import configure_logging

STATIC_UI_PATH = Path(__file__).with_name("static") / "index.html"
logger = logging.getLogger(__name__)


class RegisterRepoRequest(BaseModel):
    repo_id: str = Field(min_length=1, max_length=64)
    repo_path: str = Field(min_length=1)
    name: str | None = None


class IngestRequest(BaseModel):
    repo_id: str = "default"
    repo_path: str | None = None
    force_reindex: bool = False


class GitHubRepoRequest(BaseModel):
    repo_id: str = Field(min_length=1, max_length=64)
    github_url: str = Field(min_length=1, max_length=500)
    branch: str | None = Field(default=None, max_length=200)


GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def normalize_github_url(raw_url: str) -> tuple[str, str]:
    """Accept only public HTTPS GitHub repository URLs and return (clone_url, name)."""
    parsed = urlparse(raw_url.strip())
    if parsed.scheme != "https" or parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise HTTPException(status_code=400, detail="Use a public HTTPS GitHub URL, e.g. https://github.com/owner/repository")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise HTTPException(status_code=400, detail="GitHub URLs cannot contain credentials, query parameters, or fragments.")
    repo_path = parsed.path.strip("/")
    if repo_path.endswith(".git"):
        repo_path = repo_path[:-4]
    if not GITHUB_REPO_RE.fullmatch(repo_path):
        raise HTTPException(status_code=400, detail="GitHub URL must identify exactly one repository.")
    return f"https://github.com/{repo_path}.git", repo_path.rsplit("/", 1)[1]


def clone_or_update_github_repo(clone_url: str, target: Path, branch: str | None) -> Path:
    """Clone a public repository into DevGraph's managed workspace, or refresh its existing clone."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if (target / ".git").is_dir():
            repo = Repo(target)
            origin = repo.remotes.origin
            if origin.url != clone_url:
                raise HTTPException(status_code=409, detail="This repository ID is already linked to a different GitHub URL.")
            origin.fetch(prune=True)
            selected_branch = branch or repo.active_branch.name
            repo.git.checkout(selected_branch)
            repo.git.reset("--hard", f"origin/{selected_branch}")
        elif target.exists():
            raise HTTPException(status_code=409, detail="The managed clone location already exists but is not a Git repository.")
        else:
            kwargs: dict[str, Any] = {"depth": 1}
            if branch:
                kwargs["branch"] = branch
            Repo.clone_from(clone_url, target, **kwargs)
    except HTTPException:
        raise
    except (GitCommandError, OSError, ValueError) as exc:
        msg = str(exc)
        low = msg.lower()
        if any(
            tok in low
            for tok in (
                "authentication failed",
                "could not read username",
                "terminal prompts disabled",
                "repository not found",
                "not found",
                "403",
                "401",
            )
        ):
            raise HTTPException(
                status_code=403,
                detail=(
                    "This GitHub repository appears to be private or does not exist. "
                    "Public HTTPS repositories are supported without authentication; "
                    "GitHub OAuth for private repositories is planned."
                ),
            ) from exc
        raise HTTPException(status_code=400, detail=f"Could not clone or update GitHub repository: {exc}") from exc
    return target.resolve()


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    repo_id: str = "default"
    filters: SearchFilters | None = None


def create_app(
    runtime: DevGraphRuntime | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    effective_settings = runtime.settings if runtime is not None else (settings or Settings())
    configure_logging(level=effective_settings.log_level, log_format=effective_settings.log_format)
    configured_keys = parse_api_keys(effective_settings.api_keys)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        owns_runtime = runtime is None
        rt = runtime or create_runtime(settings=effective_settings)
        app_instance.state.runtime = rt
        try:
            yield
        finally:
            if owns_runtime:
                rt.close()

    app_instance = FastAPI(
        title="DevGraph API",
        version="0.2.0",
        description="AST-Aware Multi-Language Codebase & Git-History GraphRAG Engine",
        lifespan=lifespan,
    )

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=effective_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "X-API-Key", "Content-Type", "X-Request-ID"],
    )
    app_instance.add_middleware(
        SlidingWindowRateLimitMiddleware,
        max_requests=effective_settings.rate_limit_requests,
        window_seconds=effective_settings.rate_limit_window_seconds,
    )
    app_instance.add_middleware(SecurityAndCorrelationMiddleware)
    app_instance.add_middleware(MaxBodySizeMiddleware, max_bytes=effective_settings.max_request_bytes)

    def _rt() -> DevGraphRuntime:
        return app_instance.state.runtime

    def require_role(role: str):
        def _dep(request: Request) -> str:
            return authorize_request(
                request=request,
                auth_enabled=effective_settings.auth_enabled,
                configured_keys=configured_keys,
                required_role=role,
            )

        return _dep

    @app_instance.get("/", response_class=HTMLResponse, include_in_schema=False)
    def web_ui() -> HTMLResponse:
        if STATIC_UI_PATH.exists():
            return HTMLResponse(STATIC_UI_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>DevGraph UI missing</h1>", status_code=404)

    @app_instance.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @app_instance.get("/health/ready")
    def health_ready() -> JSONResponse:
        rt = _rt()
        db_ok = rt.store.ping()
        graph_ok = rt.graph_store is not None
        ready = db_ok and graph_ok
        payload = {
            "status": "ready" if ready else "not_ready",
            "checks": {
                "storage": "ok" if db_ok else "error",
                "graph_store": "ok" if graph_ok else "error",
            },
        }
        return JSONResponse(status_code=200 if ready else 503, content=payload)

    @app_instance.get("/health")
    def health(_role: str = Depends(require_role("reader"))) -> dict[str, Any]:
        rt = _rt()
        return {
            "status": "ok",
            "storage_backend": rt.settings.storage_backend,
            "embedding_backend": rt.settings.embedding_backend,
            "reranker_backend": rt.settings.reranker_backend,
            "llm_backend": rt.settings.llm_backend,
            "graph_nodes": rt.graph_store.graph.number_of_nodes(),
            "graph_edges": rt.graph_store.graph.number_of_edges(),
        }

    @app_instance.post("/repos", response_model=RegisteredRepo)
    def register_repo(
        req: RegisterRepoRequest,
        _role: str = Depends(require_role("ingestor")),
    ) -> RegisteredRepo:
        rt = _rt()
        rid = validate_repo_id(req.repo_id)
        resolved = validate_repo_path(req.repo_path, rt.settings.allowed_repo_roots)
        repo = RegisteredRepo(
            repo_id=rid,
            name=req.name or resolved.name,
            root_path=str(resolved),
            status="registered",
        )
        return rt.store.register_repo(repo)

    @app_instance.post("/repos/github", response_model=RegisteredRepo)
    def import_github_repo(
        req: GitHubRepoRequest,
        _role: str = Depends(require_role("ingestor")),
    ) -> RegisteredRepo:
        """Clone a public GitHub repository into the managed workspace and register it."""
        rt = _rt()
        rid = validate_repo_id(req.repo_id)
        clone_url, repo_name = normalize_github_url(req.github_url)
        clone_root = rt.settings.github_clone_root.resolve()
        target = (clone_root / rid).resolve()
        if target.parent != clone_root:
            raise HTTPException(status_code=400, detail="Invalid repository ID for managed clone path.")
        resolved = clone_or_update_github_repo(clone_url, target, req.branch)
        repo = RegisteredRepo(
            repo_id=rid,
            name=repo_name,
            root_path=str(resolved),
            status="cloned",
            stats={"source": "github", "github_url": clone_url, "branch": req.branch},
        )
        return rt.store.register_repo(repo)

    @app_instance.get("/repos/{repo_id}/branches")
    def list_repo_branches(
        repo_id: str,
        _role: str = Depends(require_role("reader")),
    ) -> dict[str, Any]:
        rt = _rt()
        rid = validate_repo_id(repo_id)
        repo = rt.store.get_repo(rid)
        if repo is None:
            raise HTTPException(status_code=404, detail=f"Repository not registered: {rid}")
        repo_path = Path(repo.root_path)
        if not (repo_path / ".git").is_dir():
            return {"repo_id": rid, "current_branch": None, "branches": []}
        try:
            git_repo = Repo(repo_path)
            current = git_repo.active_branch.name if not git_repo.head.is_detached else None
            branches = sorted({b.name for b in git_repo.branches})
            if "origin" in [r.name for r in git_repo.remotes]:
                try:
                    raw_heads = str(git_repo.git.ls_remote("--heads", "origin"))
                    for line in raw_heads.splitlines():
                        if "refs/heads/" in line:
                            branches.append(line.split("refs/heads/", 1)[1].strip())
                except Exception as exc:
                    logger.warning("Could not list remote branches for %s: %s", rid, exc)
            return {
                "repo_id": rid,
                "current_branch": current,
                "branches": sorted(set(branches)),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not list branches: {exc}") from exc

    @app_instance.post("/repos/{repo_id}/sync")
    def sync_github_repo(
        repo_id: str,
        branch: str | None = Query(default=None),
        _role: str = Depends(require_role("ingestor")),
    ) -> RegisteredRepo:
        rt = _rt()
        rid = validate_repo_id(repo_id)
        registered = rt.store.get_repo(rid)
        if registered is None:
            raise HTTPException(status_code=404, detail=f"Repository not registered: {rid}")
        target = Path(registered.root_path).resolve()
        if not (target / ".git").is_dir():
            raise HTTPException(status_code=400, detail="Sync is only supported for Git-backed repositories.")
        try:
            git_repo = Repo(target)
            clone_url = git_repo.remotes.origin.url
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid Git remote: {exc}") from exc

        selected_branch = branch or (registered.stats or {}).get("branch")
        clone_or_update_github_repo(clone_url, target, selected_branch)
        updated_stats = dict(registered.stats or {})
        updated_stats["source"] = "github"
        updated_stats["github_url"] = clone_url
        if selected_branch:
            updated_stats["branch"] = selected_branch
        updated_stats["last_synced_at"] = datetime.now(timezone.utc).isoformat()
        updated = RegisteredRepo(
            repo_id=rid,
            name=registered.name,
            root_path=str(target),
            created_at=registered.created_at,
            last_ingested_at=registered.last_ingested_at,
            status="synced",
            stats=updated_stats,
        )
        return rt.store.register_repo(updated)

    @app_instance.get("/repos")
    def list_repos(_role: str = Depends(require_role("reader"))) -> dict[str, Any]:
        rt = _rt()
        repos = rt.store.list_repos()
        return {"count": len(repos), "repos": [r.model_dump() for r in repos]}

    @app_instance.get("/repos/{repo_id}", response_model=RegisteredRepo)
    def get_repo(
        repo_id: str,
        _role: str = Depends(require_role("reader")),
    ) -> RegisteredRepo:
        rt = _rt()
        rid = validate_repo_id(repo_id)
        repo = rt.store.get_repo(rid)
        if repo is None:
            raise HTTPException(status_code=404, detail=f"Repository not registered: {rid}")
        return repo

    @app_instance.delete("/repos/{repo_id}")
    def delete_repo(
        repo_id: str,
        _role: str = Depends(require_role("ingestor")),
    ) -> dict[str, Any]:
        rt = _rt()
        rid = validate_repo_id(repo_id)
        deleted_store = rt.store.delete_repo(rid)
        deleted_graph = rt.graph_store.delete_repo(rid)
        rt.graph_store.save()
        if not deleted_store and deleted_graph == 0:
            raise HTTPException(status_code=404, detail=f"Repository not found: {rid}")
        return {"repo_id": rid, "deleted": True, "graph_nodes_removed": deleted_graph}

    @app_instance.post("/ingest", response_model=IngestionStats)
    def ingest(
        req: IngestRequest,
        _role: str = Depends(require_role("ingestor")),
    ) -> IngestionStats:
        rt = _rt()
        rid = validate_repo_id(req.repo_id)
        registered = rt.store.get_repo(rid)

        if req.repo_path is not None:
            resolved = validate_repo_path(req.repo_path, rt.settings.allowed_repo_roots)
            rt.store.register_repo(
                RegisteredRepo(
                    repo_id=rid,
                    name=registered.name if registered else resolved.name,
                    root_path=str(resolved),
                )
            )
        elif registered is not None:
            candidate = Path(registered.root_path).resolve()
            managed_root = rt.settings.github_clone_root.resolve()
            # GitHub imports live in a DevGraph-controlled location and remain indexable
            # even when raw filesystem ingestion is restricted to different roots.
            if candidate == managed_root or candidate.is_relative_to(managed_root):
                resolved = candidate
            else:
                resolved = validate_repo_path(registered.root_path, rt.settings.allowed_repo_roots)
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Repository '{rid}' is not registered. Register it via POST /repos first.",
            )

        stats = rt.pipeline.ingest_repository(
            repo_path=resolved,
            repo_id=rid,
            force_reindex=req.force_reindex,
        )
        rt.store.register_repo(
            RegisteredRepo(
                repo_id=rid,
                name=registered.name if registered else resolved.name,
                root_path=str(resolved),
                last_ingested_at=datetime.now(timezone.utc).isoformat(),
                status="indexed",
                stats=stats.model_dump(),
            )
        )
        return stats

    @app_instance.post("/query", response_model=QueryResponse)
    async def query(
        req: QueryRequest,
        _role: str = Depends(require_role("reader")),
    ) -> QueryResponse:
        rt = _rt()
        rid = validate_repo_id(req.repo_id)
        return await rt.agent.aquery(query=req.query, repo_id=rid, filters=req.filters)

    @app_instance.post("/query/stream")
    async def query_stream(
        req: QueryRequest,
        _role: str = Depends(require_role("reader")),
    ) -> StreamingResponse:
        rt = _rt()
        rid = validate_repo_id(req.repo_id)

        async def _sse():
            async for item in rt.agent.astream_query(
                query=req.query,
                repo_id=rid,
                filters=req.filters,
            ):
                ev = item["event"]
                data = json.dumps(item["data"], default=str)
                yield f"event: {ev}\ndata: {data}\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    @app_instance.get("/graph/blast-radius/{symbol_or_id:path}")
    def blast_radius(
        symbol_or_id: str,
        repo_id: str = Query(default="default"),
        hops: int = Query(default=2, ge=1, le=5),
        _role: str = Depends(require_role("reader")),
    ) -> dict[str, Any]:
        rt = _rt()
        rid = validate_repo_id(repo_id)
        result = rt.graph_store.get_blast_radius(symbol_or_id, hops=hops, repo_id=rid)
        if not result.get("found"):
            raise HTTPException(status_code=404, detail=f"Symbol not found: {symbol_or_id}")
        return result

    @app_instance.get("/graph/cycles")
    def circular_dependencies(
        repo_id: str | None = Query(default=None),
        _role: str = Depends(require_role("reader")),
    ) -> dict[str, Any]:
        rt = _rt()
        rid = validate_repo_id(repo_id) if repo_id else None
        cycles = rt.graph_store.detect_circular_dependencies(repo_id=rid)
        return {"repo_id": rid, "count": len(cycles), "cycles": cycles}

    @app_instance.get("/graph/coupled")
    def coupled_modules(
        top_n: int = Query(default=10, ge=1, le=50),
        repo_id: str | None = Query(default=None),
        _role: str = Depends(require_role("reader")),
    ) -> dict[str, Any]:
        rt = _rt()
        rid = validate_repo_id(repo_id) if repo_id else None
        return {"repo_id": rid, "modules": rt.graph_store.get_highly_coupled_modules(top_n=top_n, repo_id=rid)}

    @app_instance.get("/graph/visualize")
    def visualize_graph(
        repo_id: str = Query(default="default"),
        center: str | None = Query(default=None),
        hops: int = Query(default=2, ge=1, le=4),
        max_nodes: int = Query(default=60, ge=5, le=200),
        include_commits: bool = Query(default=False),
        include_uncertain: bool = Query(default=True),
        _role: str = Depends(require_role("reader")),
    ) -> dict[str, Any]:
        rt = _rt()
        rid = validate_repo_id(repo_id)
        return rt.graph_store.get_visualization_subgraph(
            repo_id=rid,
            center=center,
            hops=hops,
            max_nodes=max_nodes,
            include_commits=include_commits,
            include_uncertain=include_uncertain,
        )

    @app_instance.get("/benchmarks/summary")
    def benchmarks_summary(_role: str = Depends(require_role("reader"))) -> dict[str, Any]:
        root_dir = Path(__file__).resolve().parents[2]
        comp_path = root_dir / "eval" / "comparison_results.json"
        ablation_path = root_dir / "eval" / "ablation_results.json"
        comparison = (
            json.loads(comp_path.read_text(encoding="utf-8"))
            if comp_path.exists()
            else None
        )
        ablation = (
            json.loads(ablation_path.read_text(encoding="utf-8"))
            if ablation_path.exists()
            else None
        )
        return {
            "comparison": comparison,
            "ablation": ablation,
            "highlights": [
                {
                    "title": "100% Local & Private Indexing",
                    "detail": "Zero cloud egress: SQLite FTS5 + IVF-Flat ANN + NetworkX + optional local Ollama run on your machine.",
                },
                {
                    "title": "Git-Aware Answers",
                    "detail": "Diff hunks are mapped directly to AST functions so you know which commit changed any symbol and why.",
                },
                {
                    "title": "Blast-Radius Analysis",
                    "detail": "1-2 hop upstream callers, downstream callees, and inheritance trees with explicit uncertain/dynamic call labels.",
                },
                {
                    "title": "Verified Citations",
                    "detail": "Every [file:start-end] and [commit:hash] citation is post-verified against retrieved AST nodes.",
                },
            ],
        }

    @app_instance.get("/symbols/{symbol_or_id:path}/commits")
    def symbol_commits(
        symbol_or_id: str,
        repo_id: str = Query(default="default"),
        limit: int = Query(default=5, ge=1, le=50),
        _role: str = Depends(require_role("reader")),
    ) -> dict[str, Any]:
        rt = _rt()
        rid = validate_repo_id(repo_id)
        commits = rt.graph_store.get_recent_commits(symbol_or_id, limit=limit, repo_id=rid)
        return {"repo_id": rid, "symbol": symbol_or_id, "commits": commits}

    @app_instance.get("/stats")
    def stats(
        repo_id: str = "default",
        _role: str = Depends(require_role("reader")),
    ) -> dict[str, Any]:
        rt = _rt()
        rid = validate_repo_id(repo_id)
        store_stats = rt.store.get_stats(repo_id=rid)
        gn, ge = rt.graph_store.get_repo_counts(repo_id=rid)
        store_stats["graph_nodes"] = gn
        store_stats["graph_edges"] = ge
        return store_stats

    return app_instance


app = create_app()
