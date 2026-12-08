"""4-stage ablation benchmark (V1 Naive -> V2 AST -> V3 Hybrid+Graph -> V4 +Reranker)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from devgraph.config import Settings
from devgraph.embeddings.embedder import LocalHashEmbedder
from devgraph.ingestion.ast_parser import PythonASTExtractor
from devgraph.ingestion.pipeline import IngestionPipeline
from devgraph.models import CodeNode, NodeType, QueryCategory
from devgraph.retrieval.agent import DevGraphAgent
from devgraph.retrieval.hybrid import HybridRetriever
from devgraph.retrieval.reranker import HeuristicCrossEncoderReranker
from devgraph.storage.graph_store import CodeGraphStore
from devgraph.storage.sqlite_store import SQLiteHybridStore
from eval.metrics import faithfulness_score, percentile_95, recall_at_k, reciprocal_rank
from eval.sample_repo import materialize_benchmark_repo

GOLDEN_SET_PATH = Path(__file__).with_name("golden_set.json")


def _ingest_naive_chunks(repo_dir: Path, store: SQLiteHybridStore, embedder: LocalHashEmbedder) -> None:
    """V1 Baseline: naive 500-char fixed-size text chunking without AST or Git enrichment."""
    extractor = PythonASTExtractor()
    py_files = extractor.discover_python_files(repo_dir)
    nodes: list[CodeNode] = []
    for fpath in py_files:
        rel = fpath.relative_to(repo_dir).as_posix()
        text = fpath.read_text(encoding="utf-8")
        lines = text.splitlines()
        step_chars = 500
        offset = 0
        chunk_idx = 0
        while offset < len(text):
            snippet = text[offset : offset + step_chars]
            start_line = text[:offset].count("\n") + 1
            end_line = start_line + max(0, snippet.count("\n"))
            nodes.append(
                CodeNode(
                    node_id=f"naive:{rel}:{chunk_idx}",
                    repo_id="v1",
                    node_type=NodeType.MODULE,
                    symbol_name=f"chunk_{chunk_idx}",
                    qualified_name=rel,
                    file_path=rel,
                    start_line=start_line,
                    end_line=min(max(1, len(lines)), end_line),
                    code_text=snippet,
                    enriched_text=snippet,
                )
            )
            offset += step_chars
            chunk_idx += 1

    embs = embedder.embed_batch([n.code_text for n in nodes])
    store.upsert_nodes(nodes, embs)


async def _evaluate_stage(
    stage_name: str,
    golden_items: list[dict[str, Any]],
    agent: DevGraphAgent,
    repo_id: str,
    enable_bm25: bool,
    enable_graph: bool,
    enable_reranker: bool,
) -> dict[str, Any]:
    recalls: list[float] = []
    mrrs: list[float] = []
    faiths: list[float] = []
    abstain_correct: list[float] = []
    latencies: list[float] = []

    for item in golden_items:
        query = item["query"]
        expected_targets = item["expected_targets"]
        expected_abstain = bool(item["expected_abstain"])

        t0 = time.perf_counter()
        res = await agent.retriever.retrieve_and_rerank(
            query=query,
            repo_id=repo_id,
            enable_bm25=enable_bm25,
            enable_graph=enable_graph,
            enable_reranker=enable_reranker,
        )
        # Synthesize grounded answer via agent nodes
        gen_out = await agent._node_generate(
            {
                "query": query,
                "category": res.category,
                "top_chunks": res.top_chunks,
                "blast_radius": res.blast_radius,
                "should_abstain": res.should_abstain,
                "stage_latencies_ms": res.stage_latencies_ms,
            }
        )
        ver_out = await agent._node_verify(
            {
                "answer": gen_out["answer"],
                "top_chunks": res.top_chunks,
            }
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(total_ms)

        from devgraph.models import QueryResponse

        q_resp = QueryResponse(
            query=query,
            category=res.category,
            answer=gen_out["answer"],
            abstained=res.should_abstain,
            citations=ver_out["citations"],
            all_citations_verified=ver_out["all_citations_verified"],
            retrieved_chunks=res.top_chunks,
            blast_radius=res.blast_radius,
            latency_ms=total_ms,
        )

        if not expected_abstain:
            # For V1 naive chunks, match target token presence in chunk text too
            if stage_name.startswith("V1"):
                matched_targets = 0
                first_rank = 0.0
                for target in expected_targets:
                    tl = target.lower()
                    if any(tl in c.code_text.lower() for c in res.top_chunks[:5]):
                        matched_targets += 1
                recalls.append(matched_targets / max(1, len(expected_targets)))
                for rank, c in enumerate(res.top_chunks[:5], start=1):
                    if any(t.lower() in c.code_text.lower() for t in expected_targets):
                        first_rank = 1.0 / rank
                        break
                mrrs.append(first_rank)
            else:
                recalls.append(recall_at_k(res.top_chunks, expected_targets, k=5))
                mrrs.append(reciprocal_rank(res.top_chunks[:5], expected_targets))
        else:
            abstain_correct.append(1.0 if res.should_abstain else 0.0)

        faiths.append(faithfulness_score(q_resp, expected_abstain=expected_abstain))

    return {
        "stage": stage_name,
        "recall_at_5": round(sum(recalls) / max(1, len(recalls)), 4),
        "mrr": round(sum(mrrs) / max(1, len(mrrs)), 4),
        "faithfulness": round(sum(faiths) / max(1, len(faiths)), 4),
        "abstention_accuracy": round(sum(abstain_correct) / max(1, len(abstain_correct)), 4),
        "p95_latency_ms": percentile_95(latencies),
        "num_queries": len(golden_items),
    }


def run_ablation_suite(output_path: Path | None = None) -> dict[str, Any]:
    golden_items = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    embedder = LocalHashEmbedder(dim=384)
    reranker = HeuristicCrossEncoderReranker()
    settings = Settings(storage_backend="sqlite", embedding_backend="local_hash")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        repo_dir = materialize_benchmark_repo(tmp_path / "bench_repo")

        # Stage V1 setup
        v1_store = SQLiteHybridStore(tmp_path / "v1.db")
        _ingest_naive_chunks(repo_dir, v1_store, embedder)
        v1_graph = CodeGraphStore()
        v1_agent = DevGraphAgent(
            HybridRetriever(v1_store, v1_graph, embedder, reranker, settings),
            settings,
        )

        # Stages V2-V4 setup (AST + Git + NetworkX)
        ast_store = SQLiteHybridStore(tmp_path / "ast.db")
        ast_graph = CodeGraphStore(tmp_path / "graph.json")
        pipeline = IngestionPipeline(store=ast_store, graph_store=ast_graph, embedder=embedder)
        ingest_stats = pipeline.ingest_repository(repo_dir, repo_id="bench")
        ast_agent = DevGraphAgent(
            HybridRetriever(ast_store, ast_graph, embedder, reranker, settings),
            settings,
        )

        async def _run_all() -> list[dict[str, Any]]:
            return [
                await _evaluate_stage(
                    "V1: Naive 500-char + Dense",
                    golden_items,
                    v1_agent,
                    "v1",
                    enable_bm25=False,
                    enable_graph=False,
                    enable_reranker=False,
                ),
                await _evaluate_stage(
                    "V2: AST Chunking + Dense",
                    golden_items,
                    ast_agent,
                    "bench",
                    enable_bm25=False,
                    enable_graph=False,
                    enable_reranker=False,
                ),
                await _evaluate_stage(
                    "V3: AST + Hybrid (Dense+BM25 RRF) + Graph 1-hop",
                    golden_items,
                    ast_agent,
                    "bench",
                    enable_bm25=True,
                    enable_graph=True,
                    enable_reranker=False,
                ),
                await _evaluate_stage(
                    "V4: V3 + Cross-Encoder Reranker",
                    golden_items,
                    ast_agent,
                    "bench",
                    enable_bm25=True,
                    enable_graph=True,
                    enable_reranker=True,
                ),
            ]

        try:
            rows = asyncio.run(_run_all())
        finally:
            v1_store.close()
            ast_store.close()

    header = "| Stage | Recall@5 | MRR | Faithfulness | Abstention Acc | p95 Latency (ms) |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['stage']} | {r['recall_at_5']:.3f} | {r['mrr']:.3f} | "
            f"{r['faithfulness']:.3f} | {r['abstention_accuracy']:.3f} | {r['p95_latency_ms']:.2f} |"
        )
    markdown_table = "\n".join(lines)

    report = {
        "ingestion": ingest_stats.model_dump(),
        "results": rows,
        "markdown_table": markdown_table,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_ablation_suite(output_path=Path("eval/ablation_results.json"))
    print(rep["markdown_table"])
