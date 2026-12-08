# DevGraph — AST-Aware Codebase & Git-History GraphRAG Engine

DevGraph is a $0-cost, local-first GraphRAG engine for software repositories. It pairs **Tree-sitter AST parsing** and **GitPython commit-to-function mapping** with **concurrent Dense + BM25 hybrid retrieval**, **Reciprocal Rank Fusion (RRF)**, **NetworkX k-hop graph expansion**, **cross-encoder reranking**, and a **LangGraph citation-verified agent**.

## Architecture

```
[Offline Ingestion Plane]
  Target Repo ──► Tree-sitter Python AST ──► Code Nodes (Module/Class/Func/Method)
              ──► GitPython Log & Diffs  ──► Commit Nodes + Diff Hunks
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
  NetworkX DiGraph               Hybrid Indexer
  (CALLS, IMPORTS, INHERITS,     (PostgreSQL pgvector HNSW + tsvector GIN,
   CONTAINS, MODIFIED_BY)         or zero-setup SQLite FTS5 + NumPy fallback)

[Online Query Plane (<100ms Retrieval)]
  User Query ──► Query Router (SYMBOL / STRUCTURAL / TEMPORAL / CONCEPTUAL)
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
   Vector Search  BM25 Search  Graph Traversal (1-2 hops)
        └───────────┼───────────┘
                    ▼
       Reciprocal Rank Fusion (RRF, k=60)
                    ▼
       Cross-Encoder Reranker (Top 20 -> Top 5, <=3,500 tokens)
                    ▼
       LangGraph Agent + Citation Verifier ([file:start-end] / [commit:hash])
```

## Quickstart (Local Zero-Dependency Mode)

Runs immediately on Python 3.11+ using embedded SQLite (`FTS5` + NumPy cosine) and NetworkX JSON persistence:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### Run Tests & 60-Question 4-Stage Ablation

```bash
pytest -v
python -m eval.run_ablation
```

### CLI Usage

```bash
# Index a Python repository incrementally (SHA-256 hash tracking)
python -m devgraph.cli ingest path/to/repo

# Query via LangGraph agent with citation verification
python -m devgraph.cli query "What breaks if I change parse_token?"

# Start FastAPI server
python -m devgraph.cli serve --host 127.0.0.1 --port 8000
```

## Production Local Stack (Docker + Postgres pgvector + Ollama + INT8 ONNX)

1. Start PostgreSQL (`pgvector`), Redis, and Ollama:
   ```bash
   docker compose up -d
   docker exec -it devgraph-ollama ollama pull qwen2.5-coder:7b
   ```
2. Install optional ML extras (`sentence-transformers`, `onnxruntime`, `ragas`):
   ```bash
   pip install -r requirements-ml.txt
   ```
3. Copy `.env.example` to `.env` and switch:
   - `DEVGRAPH_STORAGE_BACKEND=postgres`
   - `DEVGRAPH_EMBEDDING_BACKEND=bge` (`BAAI/bge-small-en-v1.5`)
   - `DEVGRAPH_RERANKER_BACKEND=onnx_int8` (`BAAI/bge-reranker-base`)
   - `DEVGRAPH_LLM_BACKEND=ollama` (`qwen2.5-coder:7b`)

## API Endpoints

- `GET /health` — Backend status and graph counts
- `POST /ingest` — Incremental SHA-256 AST + Git ingestion
- `POST /query` — Hybrid GraphRAG query with verified citations & blast radius
- `GET /graph/blast-radius/{symbol_or_id}?hops=2` — Upstream callers & downstream callees
- `GET /graph/cycles` — Circular module import detection
- `GET /graph/coupled?top_n=10` — Highest fan-in/fan-out symbols
- `GET /symbols/{symbol_or_id}/commits?limit=5` — Recent commits modifying a symbol
- `GET /stats` — Indexed file, commit, and node statistics

## Measured 4-Stage Ablation (`eval/golden_set.json`, 60 Queries)

Measured locally in zero-dependency mode (`local_hash` 384-dim + SQLite FTS5 + NetworkX + tuned heuristic cross-encoder):

| Stage | Recall@5 | MRR | Faithfulness | Abstention Acc | p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1: Naive 500-char + Dense | 0.817 | 0.832 | 1.000 | 1.000 | 7.65 |
| V2: AST Chunking + Dense | 0.922 | 0.967 | 1.000 | 1.000 | 9.35 |
| V3: AST + Hybrid (Dense+BM25 RRF) + Graph 1-hop | 0.947 | 0.970 | 1.000 | 1.000 | 14.07 |
| V4: V3 + Cross-Encoder Reranker | 0.983 | 0.970 | 1.000 | 1.000 | 21.06 |

## Value Beyond Simple Search & ChatGPT-Style RAG (`eval/real_golden_set.json`, Real DevGraph Repo + Git History)

Run `python -m eval.benchmark_comparison`:

| System | Recall@5 | MRR | Multi-Hop Blast | Git Attribution | Verified Citations | Abstention Acc | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple Code Search (Keyword / Grep) | 0.609 | 0.708 | 0.533 | 0.417 | 0.000 | 0.000 | 20.39 |
| Chat-Style Retrieval (500-char Dense RAG) | 0.532 | 0.588 | 0.433 | 0.417 | 0.000 | 0.000 | 1.64 |
| DevGraph GraphRAG (AST + Hybrid + Graph + Git + Verifier) | 0.897 | 0.981 | 0.933 | 0.917 | 1.000 | 1.000 | 109.07 |

- **100% Local & Private Indexing**: Zero cloud egress; SQLite FTS5 + IVF-Flat ANN + NetworkX run locally.
- **Git-Aware Answers**: Maps commit diffs directly to AST functions (`[commit:hash]`).
- **Blast-Radius Analysis**: 1–2 hop upstream callers & downstream callees, with dynamic Python calls explicitly labeled as uncertain.
- **Verified Citations**: Every `[file:start-end]` and `[commit:hash]` is post-verified against retrieved AST nodes.

See [DECISIONS.md](DECISIONS.md) for architecture trade-offs and symbol-resolution edge cases.
