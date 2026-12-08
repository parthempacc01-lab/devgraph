# DevGraph Operations & Production Guide

## 1. Recommended Production Architecture

For repositories exceeding ~50,000 symbols or multi-user concurrent traffic, use the **PostgreSQL (`pgvector` HNSW + `tsvector` GIN + `pg_trgm`)** storage backend rather than embedded SQLite:

- `DEVGRAPH_STORAGE_BACKEND=postgres`
- `DEVGRAPH_HNSW_EF_SEARCH=64` (raise to `128` for higher recall at slightly higher latency)
- `DEVGRAPH_EMBEDDING_BACKEND=bge` (`BAAI/bge-small-en-v1.5`)
- `DEVGRAPH_RERANKER_BACKEND=onnx_int8` (`BAAI/bge-reranker-base`)
- `DEVGRAPH_LLM_BACKEND=ollama` (`qwen2.5-coder:7b`)

Embedded SQLite uses an in-process **IVF-Flat ANN vector index** persisted alongside the database (`vector_index/*.ivf.npz`) and SQLite FTS5, making single-node local usage fast up to ~100k symbols with zero external dependencies.

## 2. Secrets Management (Docker Secrets / Secret Files)

Never commit plaintext database passwords or API tokens. `docker-compose.yml` mounts secrets from `./secrets/` (gitignored):

```bash
cp secrets/postgres_password.example secrets/postgres_password.txt
cp secrets/api_keys.example secrets/api_keys.txt
# Replace placeholders with strong random values, e.g.:
openssl rand -base64 32 > secrets/postgres_password.txt
echo "$(openssl rand -hex 24):admin,$(openssl rand -hex 24):reader" > secrets/api_keys.txt
```

`Settings` reads `DEVGRAPH_POSTGRES_PASSWORD_FILE` and `DEVGRAPH_API_KEYS_FILE` automatically at startup.

## 3. API Security Checklist Before Exposing Beyond Localhost

1. **Authentication & RBAC**: Keep `DEVGRAPH_AUTH_ENABLED=true`. Distribute `reader` keys for query-only consumers and `ingestor`/`admin` keys for repository registration/ingestion.
2. **Repository Allowlisting**: Set `DEVGRAPH_ALLOWED_REPO_ROOTS` to the explicit directory tree containing permitted repositories (e.g. `["/srv/repos"]`). Raw paths outside these roots are rejected with `403 Forbidden`.
3. **Request Limits & Rate Limiting**: Tune `DEVGRAPH_MAX_REQUEST_BYTES` (default 1 MiB) and `DEVGRAPH_RATE_LIMIT_REQUESTS` / `DEVGRAPH_RATE_LIMIT_WINDOW_SECONDS`.
4. **TLS Termination**: Terminate TLS in front of Uvicorn (Nginx, Caddy, Envoy, or cloud ALB) when binding beyond `127.0.0.1`.
5. **Remote Bind Guard**: `devgraph serve --host 0.0.0.0` refuses to start unless authentication is enabled with configured keys (or `DEVGRAPH_ALLOW_INSECURE_REMOTE=true` is explicitly set).

## 4. Health & Readiness Endpoints

- `GET /health/live` — Liveness probe (no auth). Returns `200 {"status": "alive"}` while the ASGI process is responsive.
- `GET /health/ready` — Readiness probe (no auth). Verifies database connectivity (`SELECT 1`), vector/graph store availability, and returns `200 {"status": "ready"}` or `503 {"status": "not_ready"}`.
- `GET /health` — Detailed backend & graph summary (requires `reader` auth when `auth_enabled=true`).

## 5. Database Migrations

Versioned forward migrations (`schema_migrations`) are applied automatically on store initialization and can also be executed explicitly before rolling out a new release:

```bash
python -m devgraph.cli migrate
```

## 6. Backup & Restore Guidance

### SQLite + NetworkX + IVF Index Mode
1. **Online WAL-safe SQLite backup** (never copy a live WAL-mode `.db` file directly without `.backup` or quiescing writes):
   ```bash
   sqlite3 .devgraph_data/devgraph.db ".backup '/backups/devgraph-$(date +%F).db'"
   ```
2. **Graph & Vector Index snapshot**: Copy `.devgraph_data/code_graph.json` and `.devgraph_data/vector_index/` alongside the `.db` backup (note: vector index sidecars can also be automatically rebuilt from `code_nodes` on startup if omitted).
3. **Restore test**: Verify integrity with `sqlite3 /backups/devgraph.db "PRAGMA integrity_check;"` and start against a staging directory before promoting.

### PostgreSQL (`pgvector`) Mode
1. **Logical backup**:
   ```bash
   pg_dump -Fc -U devgraph -h localhost devgraph -f /backups/devgraph-$(date +%F).dump
   ```
2. **Restore**:
   ```bash
   pg_restore -U devgraph -d devgraph --clean --if-exists /backups/devgraph-YYYY-MM-DD.dump
   ```
3. **Graph JSON snapshot**: Back up `DEVGRAPH_GRAPH_PATH` (`code_graph.json`) on the same schedule, or re-trigger `POST /ingest` with `force_reindex=true` to regenerate graph edges deterministically.

## 7. Structured Logs & Retrieval Stage Tracing

- Set `DEVGRAPH_LOG_FORMAT=json` for single-line JSON logs containing `timestamp`, `level`, `request_id`, `trace_id`, and `extra_fields`.
- Every `/query` and `/query/stream` request creates OpenTelemetry spans (`devgraph.classify`, `devgraph.embed_query`, `devgraph.search.*`, `devgraph.rrf_fusion`, `devgraph.graph_expand`, `devgraph.rerank`, `devgraph.generate`, `devgraph.verify_citations`) and returns `X-Request-ID`, `X-Trace-ID`, `trace_id`, and `stage_latencies_ms`.
