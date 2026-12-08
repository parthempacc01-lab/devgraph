"""Command-line interface for DevGraph indexing, querying, migrations, serving, and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from devgraph.api.deps import create_runtime
from devgraph.api.security import parse_api_keys, validate_repo_id
from devgraph.config import Settings
from devgraph.models import RegisteredRepo
from devgraph.observability import configure_logging
from devgraph.storage import create_hybrid_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="devgraph", description="DevGraph GraphRAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index a multi-language Git repository")
    p_ingest.add_argument("repo_path", type=Path)
    p_ingest.add_argument("--repo-id", default="default")
    p_ingest.add_argument("--force", action="store_true")

    p_query = sub.add_parser("query", help="Run a hybrid GraphRAG query")
    p_query.add_argument("question", type=str)
    p_query.add_argument("--repo-id", default="default")

    p_repos = sub.add_parser("repos", help="Manage registered repositories")
    repos_sub = p_repos.add_subparsers(dest="repos_cmd", required=True)
    p_reg = repos_sub.add_parser("register", help="Register a repository path")
    p_reg.add_argument("repo_id", type=str)
    p_reg.add_argument("repo_path", type=Path)
    p_reg.add_argument("--name", default=None)
    repos_sub.add_parser("list", help="List registered repositories")

    sub.add_parser("migrate", help="Apply database schema migrations")

    p_serve = sub.add_parser("serve", help="Start the FastAPI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_eval = sub.add_parser("eval", help="Run the 4-stage ablation benchmark")
    p_eval.add_argument("--output", type=Path, default=Path("eval/ablation_results.json"))

    args = parser.parse_args(argv)
    cfg = Settings()
    configure_logging(level=cfg.log_level, log_format=cfg.log_format)

    if args.command == "serve":
        is_local = args.host in ("127.0.0.1", "localhost", "::1")
        configured_keys = parse_api_keys(cfg.api_keys)
        if not is_local and (not cfg.auth_enabled or not configured_keys) and not cfg.allow_insecure_remote:
            print(
                "Refusing to bind beyond localhost without authentication and configured API keys. "
                "Set DEVGRAPH_AUTH_ENABLED=true and DEVGRAPH_API_KEYS (or DEVGRAPH_API_KEYS_FILE), "
                "or pass DEVGRAPH_ALLOW_INSECURE_REMOTE=true explicitly.",
                file=sys.stderr,
            )
            return 2
        uvicorn.run("devgraph.api.app:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "migrate":
        store = create_hybrid_store(cfg)
        try:
            print(json.dumps({"status": "migrated", "backend": cfg.storage_backend}, indent=2))
        finally:
            store.close()
        return 0

    if args.command == "eval":
        from eval.run_ablation import run_ablation_suite

        report = run_ablation_suite(output_path=args.output)
        print(report["markdown_table"])
        return 0

    rt = create_runtime(cfg)
    try:
        if args.command == "repos":
            if args.repos_cmd == "register":
                rid = validate_repo_id(args.repo_id)
                resolved = args.repo_path.resolve(strict=True)
                reg = rt.store.register_repo(
                    RegisteredRepo(
                        repo_id=rid,
                        name=args.name or resolved.name,
                        root_path=str(resolved),
                    )
                )
                print(json.dumps(reg.model_dump(), indent=2))
            elif args.repos_cmd == "list":
                print(json.dumps([r.model_dump() for r in rt.store.list_repos()], indent=2))
        elif args.command == "ingest":
            rid = validate_repo_id(args.repo_id)
            resolved = args.repo_path.resolve(strict=True)
            rt.store.register_repo(
                RegisteredRepo(repo_id=rid, name=resolved.name, root_path=str(resolved))
            )
            stats = rt.pipeline.ingest_repository(
                repo_path=resolved,
                repo_id=rid,
                force_reindex=args.force,
            )
            print(json.dumps(stats.model_dump(), indent=2))
        elif args.command == "query":
            resp = rt.agent.query(query=args.question, repo_id=args.repo_id)
            print(f"[{resp.category.value}] ({resp.latency_ms:.1f} ms) abstained={resp.abstained}")
            print(resp.answer)
            print(f"Citations verified: {resp.all_citations_verified} ({len(resp.citations)} citations)")
    finally:
        rt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
