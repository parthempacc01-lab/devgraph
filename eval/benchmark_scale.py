"""Scale benchmark comparing legacy SQLite brute-force scan vs IVF-Flat ANN vector index at 10k/100k+ symbols."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from devgraph.models import CodeNode, NodeType, make_node_id
from devgraph.storage.sqlite_store import SQLiteHybridStore


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def benchmark_scale(
    sizes: tuple[int, ...] = (1_000, 10_000, 100_000),
    dim: int = 384,
    num_queries: int = 30,
    top_k: int = 10,
    run_bruteforce_at_100k: bool = False,
) -> dict[str, Any]:
    """Benchmark ingestion, IVF index build, and dense query latency/recall at multiple scales."""
    rng = np.random.default_rng(42)
    results: list[dict[str, Any]] = []

    for n in sizes:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / f"bench_{n}.db"
            store = SQLiteHybridStore(db_path=db_path, embedding_dim=dim)
            try:
                # Generate clustered synthetic embeddings (realistic code topic structure)
                n_topics = min(64, max(8, n // 200))
                centers = rng.normal(size=(n_topics, dim)).astype(np.float32)
                centers /= np.linalg.norm(centers, axis=1, keepdims=True)
                topic_ids = rng.integers(0, n_topics, size=n)
                vecs = centers[topic_ids] + 0.08 * rng.normal(size=(n, dim)).astype(np.float32)
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

                t_ingest0 = time.perf_counter()
                batch_size = 2000
                for start in range(0, n, batch_size):
                    end = min(n, start + batch_size)
                    nodes = [
                        CodeNode(
                            node_id=make_node_id("bench", "fn", f"mod_{i // 20}.py", f"sym_{i}"),
                            repo_id="bench",
                            node_type=NodeType.FUNCTION,
                            symbol_name=f"sym_{i}",
                            qualified_name=f"mod_{i // 20}.sym_{i}",
                            file_path=f"pkg/mod_{i // 20}.py",
                            start_line=1,
                            end_line=10,
                            code_text=f"def sym_{i}(): return {i}",
                            enriched_text=f"File: pkg/mod_{i // 20}.py | Symbol: sym_{i}",
                            language="python",
                        )
                        for i in range(start, end)
                    ]
                    store.upsert_nodes(nodes, vecs[start:end].tolist(), persist_index=False)
                store.flush_index("bench")
                ingest_ms = round((time.perf_counter() - t_ingest0) * 1000.0, 2)

                # Generate query vectors near real symbols
                q_indices = rng.choice(n, size=num_queries, replace=False)
                queries = (vecs[q_indices] + 0.1 * rng.normal(size=(num_queries, dim)).astype(np.float32))
                queries /= np.linalg.norm(queries, axis=1, keepdims=True)

                # Warmup 1 query
                store.search_dense(queries[0].tolist(), top_k=top_k, repo_id="bench")

                ivf_latencies: list[float] = []
                ivf_hits: list[list[str]] = []
                for q in queries:
                    t0 = time.perf_counter()
                    res = store.search_dense(q.tolist(), top_k=top_k, repo_id="bench")
                    ivf_latencies.append((time.perf_counter() - t0) * 1000.0)
                    ivf_hits.append([r.node_id for r in res])

                bf_latencies: list[float] = []
                recall_vs_exact: float | None = None
                if n <= 10_000 or run_bruteforce_at_100k:
                    recalls: list[float] = []
                    for idx, q in enumerate(queries):
                        t0 = time.perf_counter()
                        bf_res = store.search_dense_bruteforce(q.tolist(), top_k=top_k, repo_id="bench")
                        bf_latencies.append((time.perf_counter() - t0) * 1000.0)
                        exact_ids = {r.node_id for r in bf_res}
                        ivf_ids = set(ivf_hits[idx])
                        recalls.append(len(exact_ids & ivf_ids) / max(1, len(exact_ids)))
                    recall_vs_exact = round(sum(recalls) / len(recalls), 4)
                else:
                    # Exact recall check via matrix slice on query set (without SQLite full row deserialization)
                    recalls = []
                    for idx, q in enumerate(queries):
                        sims = vecs @ q
                        top_exact = np.argpartition(sims, -top_k)[-top_k:]
                        exact_ids = {
                            make_node_id("bench", "fn", f"mod_{int(i) // 20}.py", f"sym_{int(i)}")
                            for i in top_exact.tolist()
                        }
                        recalls.append(len(exact_ids & set(ivf_hits[idx])) / max(1, len(exact_ids)))
                    recall_vs_exact = round(sum(recalls) / len(recalls), 4)

                ivf_p50 = _percentile(ivf_latencies, 50)
                ivf_p95 = _percentile(ivf_latencies, 95)
                bf_p50 = _percentile(bf_latencies, 50) if bf_latencies else None
                bf_p95 = _percentile(bf_latencies, 95) if bf_latencies else None

                results.append(
                    {
                        "symbols": n,
                        "dim": dim,
                        "ingest_total_ms": ingest_ms,
                        "ivf_p50_ms": ivf_p50,
                        "ivf_p95_ms": ivf_p95,
                        "ivf_qps": round(1000.0 / max(0.01, sum(ivf_latencies) / len(ivf_latencies)), 1),
                        "bruteforce_sqlite_p50_ms": bf_p50,
                        "bruteforce_sqlite_p95_ms": bf_p95,
                        "ann_recall_at_10_vs_exact": recall_vs_exact,
                    }
                )
            finally:
                store.close()

    return {"results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark DevGraph vector index at 1k/10k/100k symbols")
    parser.add_argument("--sizes", default="1000,10000,100000")
    parser.add_argument("--output", type=Path, default=Path("eval/scale_benchmark_results.json"))
    args = parser.parse_args()

    sizes = tuple(int(s.strip()) for s in args.sizes.split(",") if s.strip())
    report = benchmark_scale(sizes=sizes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
