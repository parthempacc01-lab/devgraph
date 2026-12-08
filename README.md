# DevGraph

**Local-first, Git-aware codebase intelligence.** DevGraph indexes a repository, builds a code and Git-history graph, and answers engineering questions with verified file-and-line citations.

It is designed for questions that basic text search and general chat struggle to answer reliably:

- What breaks if I change this function?
- Which callers, imports, or subclasses depend on this symbol?
- Where was this behavior changed in Git history?
- How does a request travel through the codebase?

## Why DevGraph?

DevGraph keeps code analysis local while combining AST-aware symbols, hybrid retrieval, graph traversal, and commit mapping. It provides a repeatable evidence trail instead of relying on manually pasted chat context.

| Capability | DevGraph |
| --- | --- |
| Local source-code indexing | Yes |
| Exact file and line citations | Yes |
| Git commit-to-symbol mapping | Yes |
| Blast-radius and dependency analysis | Yes |
| Public GitHub repository import | Yes |
| Python, TypeScript/JavaScript, Go, Java, and Rust | Yes |

## Features

- AST and structural extraction for Python, TypeScript/JavaScript, Go, Java, and Rust.
- Incremental SHA-256 ingestion: only changed files are re-parsed and re-embedded.
- Dense + BM25 hybrid retrieval, reciprocal-rank fusion, graph expansion, and reranking.
- Code graph relationships: `CALLS`, `IMPORTS`, `INHERITS`, `CONTAINS`, and `MODIFIED_BY`.
- Git-aware answers with commit citations and symbol-level diff mapping.
- Built-in local web UI, REST API, SSE query streaming, repository filters, and graph explorer.
- Public GitHub clone/import and sync endpoints; clones remain in DevGraph's local managed workspace.
- SQLite + IVF-Flat ANN local mode, with optional PostgreSQL/pgvector support.

## Quick start

Requires Python 3.11+.

```powershell
git clone https://github.com/parthempacc01-lab/devgraph.git
cd devgraph
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a local `.env` file for a simple personal setup:

```env
DEVGRAPH_AUTH_ENABLED=false
DEVGRAPH_ALLOWED_REPO_ROOTS=["C:/Users/your-name"]
```

Start the app and open the local UI:

```powershell
python -m devgraph.cli serve --host 127.0.0.1 --port 8000
```

Visit [http://127.0.0.1:8000](http://127.0.0.1:8000). The interactive API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Index a repository

### Local folder

```powershell
python -m devgraph.cli ingest C:\path\to\repository --repo-id my-project
python -m devgraph.cli query "What breaks if I change parse_token?" --repo-id my-project
```

The folder must be inside `DEVGRAPH_ALLOWED_REPO_ROOTS` when using the web API.

### Public GitHub repository

From the web UI, enter a repository ID and public HTTPS URL:

```text
Repository ID: fastapi
GitHub URL:     https://github.com/fastapi/fastapi
```

Select **Clone & Register**, then **Ingest Selected**. DevGraph stores the checkout under `.devgraph_data/repos/`; it never sends repository source to a cloud service. Private repositories require authentication support and are intentionally not accepted by the public URL importer.

## Example questions

```text
What does ingest_repository do?
Which functions call resolve_repository_edges?
What is the blast radius if search_dense changes?
How does checkout_endpoint reach finalize_invoice?
Why was parse_token modified recently?
```

## Architecture

```text
Repository / GitHub clone
        │
        ├── AST + structural parsing ──> symbols and relationships
        ├── Git diffs ────────────────> commit-to-symbol links
        └── embeddings + FTS ─────────> hybrid retrieval index
                                        │
Question ──> Dense + BM25 + exact symbol lookup ──> RRF ──> graph expansion
                                        │
                                  reranking + citation verification
                                        │
                         answer, citations, confidence, blast radius
```

## API overview

| Endpoint | Purpose |
| --- | --- |
| `POST /repos` | Register a local folder repository |
| `POST /repos/github` | Clone and register a public GitHub repository |
| `POST /repos/{repo_id}/sync` | Fetch the latest changes for a Git-backed repository |
| `POST /ingest` | Incrementally index a registered repository |
| `POST /query` | Return a grounded GraphRAG answer |
| `POST /query/stream` | Stream query stages and final answer with SSE |
| `GET /graph/visualize` | Return a visualization-ready graph subgraph |
| `GET /graph/blast-radius/{symbol}` | Show upstream/downstream change impact |

Authentication is enabled by default. Configure `DEVGRAPH_API_KEYS` or `DEVGRAPH_API_KEYS_FILE` for shared deployments. Disable it only for local personal development.

## Quality checks

```powershell
pip install -e ".[dev]"
ruff check devgraph eval tests
mypy devgraph
bandit -r devgraph -c pyproject.toml
pip-audit -r requirements.txt --strict
pytest -v
python -m eval.run_ablation
```

GitHub Actions runs these checks on pushes and pull requests.

## Evaluation

The included synthetic ablation suite measures the impact of AST chunking, hybrid retrieval, graph expansion, and reranking. Run:

```powershell
python -m eval.run_ablation
python -m eval.benchmark_comparison
python -m eval.benchmark_scale
```

Use these as regression checks; validate performance on your own repositories before making production latency or quality claims.

## Optional production stack

For PostgreSQL/pgvector, Redis, and Ollama:

```powershell
docker compose up -d
docker exec -it devgraph-ollama ollama pull qwen2.5-coder:7b
pip install -r requirements-ml.txt
```

See [DECISIONS.md](DECISIONS.md) for design trade-offs and [docs/OPERATIONS.md](docs/OPERATIONS.md) for operational guidance.
