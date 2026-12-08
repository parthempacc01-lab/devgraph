# DevGraph — AST-Aware Codebase & Git-History GraphRAG Engine

DevGraph is a local-first GraphRAG engine for software repositories. It combines **AST-aware code parsing**, **Git-history mapping**, **hybrid search**, and a **dependency graph** to answer questions with verified file/line and commit citations.

Use it to explore an unfamiliar repository, trace callers, estimate the blast radius of a change, and ask Git-aware questions without uploading source code to a hosted service.

### Highlights

- Index local folders or clone a **public GitHub repository** directly from the UI.
- Parse Python, TypeScript/JavaScript, Go, Java, and Rust source files.
- Explain why each symbol was retrieved and flag ambiguous or unresolved static links.
- Inspect a focused call graph, query with SSE streaming, and sync GitHub clones before re-indexing.

## Architecture

```
[Offline Ingestion Plane]
  Local Repo / GitHub Clone ──► AST & Structural Parsers ──► Code Nodes (Module/Class/Func/Method)
              ──► GitPython Log & Diffs  ──► Commit Nodes + Diff Hunks
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
  NetworkX DiGraph               Hybrid Indexer
  (CALLS, IMPORTS, INHERITS,     (PostgreSQL pgvector HNSW + tsvector GIN,
   CONTAINS, MODIFIED_BY)         or zero-setup SQLite FTS5 + IVF-Flat ANN)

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

## Quickstart (Local Mode)

Runs on Python 3.11+ using embedded SQLite, FTS5, IVF-Flat ANN, and NetworkX persistence:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

For a simple personal setup, create `.env`:

```env
DEVGRAPH_AUTH_ENABLED=false
DEVGRAPH_ALLOWED_REPO_ROOTS=["C:/Users/your-name"]
```

Start the built-in web UI and API:

```bash
python -m devgraph.cli serve --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the UI or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for API documentation.

### Run Tests & 60-Question 4-Stage Ablation

```bash
pytest -v
python -m eval.run_ablation
```

### Local repository CLI usage

```bash
# Index a Python repository incrementally (SHA-256 hash tracking)
python -m devgraph.cli ingest path/to/repo --repo-id my-project

# Query via LangGraph agent with citation verification
python -m devgraph.cli query "What breaks if I change parse_token?" --repo-id my-project
```

### Import a public GitHub repository

In the web UI, enter a repository ID and a public HTTPS URL such as `https://github.com/encode/httpx`, select **Import GitHub Repo**, then select **Ingest**. DevGraph stores the clone locally under `.devgraph_data/repos/`; do not put tokens or credentials in the URL.

Use **Sync Latest** to fetch changes for a Git-backed repository before re-indexing it.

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

- `GET /health/live` and `GET /health/ready` — Liveness and readiness checks
- `POST /repos` — Register a local repository
- `POST /repos/github` — Clone and register a public GitHub repository
- `POST /repos/{repo_id}/sync` — Sync a Git-backed repository
- `POST /ingest` — Incremental SHA-256 AST + Git ingestion
- `POST /query` — Hybrid GraphRAG query with verified citations & blast radius
- `POST /query/stream` — SSE query stream
- `GET /graph/visualize` — Visualization-ready graph subgraph
- `GET /graph/blast-radius/{symbol_or_id}?hops=2` — Upstream callers & downstream callees
- `GET /graph/cycles` — Circular module import detection
- `GET /graph/coupled?top_n=10` — Highest fan-in/fan-out symbols
- `GET /symbols/{symbol_or_id}/commits?limit=5` — Recent commits modifying a symbol
- `GET /stats` — Indexed file, commit, and node statistics

Authentication is enabled by default. For local-only development, set `DEVGRAPH_AUTH_ENABLED=false`; configure API keys and allowed repository roots for shared deployments.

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

## Development checks

```bash
pip install -e ".[dev]"
ruff check devgraph eval tests
mypy devgraph
bandit -r devgraph -c pyproject.toml
pytest -v
```

GitHub Actions runs linting, type checking, security scanning, dependency auditing, tests, and the ablation regression suite on pushes and pull requests.
