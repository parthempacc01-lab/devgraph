# DevGraph Architecture & Engineering Trade-offs (`DECISIONS.md`)

## 1. AST-Boundary Chunking vs. Fixed-Size Character Chunking
- **Decision**: Parse `.py` files with `tree-sitter-python` into `module`, `class`, `function`, and `method` nodes, preserving exact line ranges (`start_line`, `end_line`), decorators, docstrings, and scope-qualified names.
- **Trade-off**: Fixed 500-character chunking splits signatures from bodies and loses parent class context. AST chunking keeps semantic units intact and enables exact `[file_path:start_line-end_line]` citation verification.
- **Limitation**: Very large functions (>1,000 lines) can consume a large slice of the 3,500-token budget; handled via token-budget filtering during reranking (`apply_token_budget`).

## 2. Incremental Re-indexing via SHA-256 File Hashes
- **Decision**: Persist a SHA-256 digest per `(repo_id, file_path)` in `file_hashes`. On re-ingestion, only added/modified files are re-parsed and re-embedded; deleted files are pruned cleanly.
- **Trade-off**: Cross-file edges (`CALLS`, `IMPORTS`, `INHERITS`) are recomputed in memory across the current symbol table whenever any file changes so graph edges stay globally consistent, while avoiding expensive re-embedding of unchanged files.

## 3. Symbol Resolution Edge Cases & Uncertainty Labeling
- **Decision**: Build a per-file import table handling `import x as y`, `from a.b import c as d`, and relative imports (`from .utils import ...`), plus `self.method()` / `cls.method()` resolution keyed by `(file_path, parent_symbol)`.
- **Edge Cases & Limits**:
  - Dynamic dispatch (`getattr`, dependency-injection containers, monkey-patching, duck-typed `obj.method()` where `obj` type is unknown statically) cannot be resolved with 100% certainty by static AST alone.
  - Rather than inventing false-positive graph edges, `resolve_repository_edges` marks unique symbol matches as `confidence="resolved"`, multi-candidate dynamic names as `confidence="ambiguous"` (weighted `0.7`), and stdlib/third-party symbols as `confidence="external"` (`ext_mod:` / `ext_sym:`).

## 4. Dual Storage Architecture (PostgreSQL pgvector+tsvector & Embedded SQLite+FTS5)
- **Decision**: Define a single `BaseHybridStore` contract implemented by both `PostgresHybridStore` (`pgvector` HNSW + `tsvector` GIN + `pg_trgm`) and `SQLiteHybridStore` (SQLite FTS5 `unicode61 tokenchars '_'` + NumPy float32 cosine search).
- **Trade-off**: Production deployments use `docker-compose.yml` (`pgvector/pgvector:pg16` + Redis + Ollama) for scalable concurrent vector/BM25 search; local development and CI run immediately with zero external services on SQLite + NetworkX.

## 5. Concurrent Hybrid Retrieval + RRF + Graph Expansion + Reranking
- **Decision**: Run dense vector search (top 25) and BM25 lexical search (top 25) concurrently via `asyncio.gather`, fuse with Reciprocal Rank Fusion ($k=60$) weighted by query category (`SYMBOL`, `STRUCTURAL`, `TEMPORAL`, `CONCEPTUAL`), expand the top 5 seeds with 1-hop `CALLS`/`INHERITS`/`MODIFIED_BY` neighbors from NetworkX, and rerank Top 20 -> Top 5 under a strict 3,500-token budget.
- **Why RRF + BM25**: Dense embeddings blur exact error codes and snake_case identifiers (`parse_token`, `ExpiredTokenError`); BM25 + exact symbol lookup preserve lexical precision while RRF normalizes incompatible score scales without hyperparameter tuning.

## 6. Grounded Generation & Abstention Guardrails
- **Decision**: Wrap retrieval, generation, and verification in a `LangGraph` `StateGraph`. Every `[file_path:start_line-end_line]` and `[commit:short_hash]` citation in the generated answer is post-verified against the retrieved context chunks.
- **Abstention**: Queries referencing missing identifiers or falling below lexical/dense grounding thresholds trigger explicit abstention instead of hallucinating plausible-sounding code.
