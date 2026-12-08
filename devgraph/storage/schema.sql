-- PostgreSQL + pgvector + tsvector schema for DevGraph

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS code_nodes (
    node_id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL DEFAULT 'default',
    node_type TEXT NOT NULL,
    symbol_name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    parent_symbol TEXT,
    docstring TEXT,
    code_text TEXT NOT NULL,
    enriched_text TEXT NOT NULL DEFAULT '',
    file_hash TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'python',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(384),
    fts tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(symbol_name, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(qualified_name, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(file_path, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(enriched_text, '')), 'C')
    ) STORED
);

CREATE INDEX IF NOT EXISTS idx_code_nodes_repo ON code_nodes (repo_id);
CREATE INDEX IF NOT EXISTS idx_code_nodes_file ON code_nodes (repo_id, file_path);
CREATE INDEX IF NOT EXISTS idx_code_nodes_symbol ON code_nodes (symbol_name);
CREATE INDEX IF NOT EXISTS idx_code_nodes_symbol_trgm ON code_nodes USING GIN (symbol_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_code_nodes_fts ON code_nodes USING GIN (fts);
CREATE INDEX IF NOT EXISTS idx_code_nodes_embedding_hnsw
    ON code_nodes USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE IF NOT EXISTS file_hashes (
    repo_id TEXT NOT NULL DEFAULT 'default',
    file_path TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (repo_id, file_path)
);

CREATE TABLE IF NOT EXISTS commits (
    repo_id TEXT NOT NULL DEFAULT 'default',
    commit_hash TEXT NOT NULL,
    short_hash TEXT NOT NULL,
    author TEXT NOT NULL,
    committed_date TEXT NOT NULL,
    message TEXT NOT NULL,
    changed_files JSONB NOT NULL DEFAULT '[]'::jsonb,
    hunks JSONB NOT NULL DEFAULT '[]'::jsonb,
    modified_node_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (repo_id, commit_hash)
);

CREATE INDEX IF NOT EXISTS idx_commits_date ON commits (repo_id, committed_date DESC);
CREATE INDEX IF NOT EXISTS idx_code_nodes_repo_lang ON code_nodes (repo_id, language, node_type);

CREATE TABLE IF NOT EXISTS repos (
    repo_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_ingested_at TEXT,
    status TEXT NOT NULL DEFAULT 'registered',
    stats_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO schema_migrations (version, name) VALUES
    (1, 'initial_code_nodes_fts_hashes_commits'),
    (2, 'add_repos_registry_and_language_indexes')
ON CONFLICT (version) DO NOTHING;
