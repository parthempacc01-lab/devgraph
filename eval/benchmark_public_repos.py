"""Benchmark DevGraph on real public GitHub repositories with Git commit history."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from git import Repo

from devgraph.config import Settings
from devgraph.embeddings.embedder import LocalHashEmbedder
from devgraph.ingestion.pipeline import IngestionPipeline
from devgraph.retrieval.agent import DevGraphAgent
from devgraph.retrieval.hybrid import HybridRetriever
from devgraph.retrieval.reranker import HeuristicCrossEncoderReranker
from devgraph.storage.graph_store import CodeGraphStore
from devgraph.storage.sqlite_store import SQLiteHybridStore
from eval.metrics import percentile_95, recall_at_k, reciprocal_rank

PUBLIC_REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo_id": "itsdangerous",
        "url": "https://github.com/pallets/itsdangerous.git",
        "queries": [
            {"query": "Where is URLSafeTimedSerializer implemented?", "targets": ["URLSafeTimedSerializer"]},
            {"query": "What breaks if I change Signer.sign?", "targets": ["sign"]},
            {"query": "How does TimedSerializer.loads validate max_age?", "targets": ["loads"]},
            {"query": "What recent commits touched Serializer or Signer?", "targets": ["Serializer", "Signer"]},
        ],
    },
    {
        "repo_id": "httpx",
        "url": "https://github.com/encode/httpx.git",
        "queries": [
            {"query": "Where is AsyncClient.get implemented?", "targets": ["AsyncClient", "get"]},
            {"query": "What breaks if I change Client.send?", "targets": ["send", "Client"]},
            {"query": "How does Response.raise_for_status work?", "targets": ["raise_for_status"]},
            {"query": "What recent commits modified httpx client or transport?", "targets": ["Client", "AsyncClient"]},
        ],
    },
    {
        "repo_id": "click",
        "url": "https://github.com/pallets/click.git",
        "queries": [
            {"query": "Where is Command.main implemented?", "targets": ["Command", "main"]},
            {"query": "What breaks if I change Context.invoke?", "targets": ["invoke", "Context"]},
            {"query": "How does Option.handle_parse_result work?", "targets": ["handle_parse_result"]},
            {"query": "What recent commits touched Command or Option?", "targets": ["Command", "Option"]},
        ],
    },
]


async def _eval_repo(spec: dict[str, Any], tmp_root: Path) -> dict[str, Any]:
    repo_id = spec["repo_id"]
    repo_dir = tmp_root / repo_id
    t_clone0 = time.perf_counter()
    Repo.clone_from(spec["url"], repo_dir, depth=25)
    clone_ms = round((time.perf_counter() - t_clone0) * 1000.0, 2)

    store = SQLiteHybridStore(tmp_root / f"{repo_id}.db")
    graph_store = CodeGraphStore(tmp_root / f"{repo_id}_graph.json")
    embedder = LocalHashEmbedder(dim=384)
    settings = Settings(storage_backend="sqlite", embedding_backend="local_hash")

    stats = IngestionPipeline(store, graph_store, embedder, git_max_commits=25).ingest_repository(
        repo_dir, repo_id=repo_id
    )
    agent = DevGraphAgent(
        HybridRetriever(store, graph_store, embedder, HeuristicCrossEncoderReranker(), settings),
        settings,
    )

    recalls: list[float] = []
    mrrs: list[float] = []
    latencies: list[float] = []
    verified_count = 0
    git_example: dict[str, Any] | None = None

    try:
        for qspec in spec["queries"]:
            resp = await agent.aquery(qspec["query"], repo_id=repo_id)
            latencies.append(resp.latency_ms)
            rec = recall_at_k(resp.retrieved_chunks, qspec["targets"], k=5)
            mrr = reciprocal_rank(resp.retrieved_chunks[:5], qspec["targets"])
            recalls.append(rec)
            mrrs.append(mrr)
            if resp.all_citations_verified:
                verified_count += 1
            if "recent commit" in qspec["query"].lower():
                git_example = {
                    "query": qspec["query"],
                    "answer_preview": resp.answer[:450],
                    "all_citations_verified": resp.all_citations_verified,
                    "latency_ms": resp.latency_ms,
                }
    finally:
        store.close()

    ordered_lat = sorted(latencies)
    p50 = round(ordered_lat[len(ordered_lat) // 2], 2) if ordered_lat else 0.0
    return {
        "repo_id": repo_id,
        "url": spec["url"],
        "clone_ms": clone_ms,
        "indexing_ms": stats.duration_ms,
        "files_scanned": stats.files_scanned,
        "nodes_indexed": stats.nodes_indexed,
        "edges_indexed": stats.edges_indexed,
        "commits_indexed": stats.commits_indexed,
        "recall_at_5": round(sum(recalls) / max(1, len(recalls)), 4),
        "mrr": round(sum(mrrs) / max(1, len(mrrs)), 4),
        "citation_verification_rate": round(verified_count / max(1, len(spec["queries"])), 4),
        "p50_latency_ms": p50,
        "p95_latency_ms": percentile_95(latencies),
        "git_aware_example": git_example,
    }


def run_public_benchmarks(output_path: Path | None = None) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for spec in PUBLIC_REPO_SPECS:
            results.append(asyncio.run(_eval_repo(spec, tmp_root)))

    header = "| Repository | Files | Nodes | Edges | Commits | Index (ms) | Recall@5 | MRR | p95 (ms) |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for r in results:
        lines.append(
            f"| {r['repo_id']} | {r['files_scanned']} | {r['nodes_indexed']} | "
            f"{r['edges_indexed']} | {r['commits_indexed']} | {r['indexing_ms']:.1f} | "
            f"{r['recall_at_5']:.3f} | {r['mrr']:.3f} | {r['p95_latency_ms']:.1f} |"
        )
    report = {"results": results, "markdown_table": "\n".join(lines)}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark DevGraph on real public GitHub repositories")
    parser.add_argument("--output", type=Path, default=Path("eval/public_repo_benchmarks.json"))
    args = parser.parse_args()
    rep = run_public_benchmarks(output_path=args.output)
    print(rep["markdown_table"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
