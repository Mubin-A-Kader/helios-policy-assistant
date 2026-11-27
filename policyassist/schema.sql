CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Source of truth for each document and who may see it. Retrieval JOINs this
-- table, so an ACL change applies instantly and only 'ready' docs are searchable.
CREATE TABLE IF NOT EXISTS documents (
    doc_id     text PRIMARY KEY,
    title      text NOT NULL DEFAULT '',
    groups     text[] NOT NULL CHECK (cardinality(groups) > 0),
    status     text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'indexing', 'ready', 'failed')),
    file_hash  text,
    error      text,
    indexed_at timestamptz,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_groups_idx ON documents USING gin (groups);
-- where the file came from; pruning one source never deletes the other's documents
ALTER TABLE documents ADD COLUMN IF NOT EXISTS source text NOT NULL DEFAULT 'corpus'
    CHECK (source IN ('corpus', 'upload'));

CREATE TABLE IF NOT EXISTS chunks (
    id           text PRIMARY KEY,
    doc_id       text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    doc_title    text NOT NULL,
    section      text NOT NULL,
    text         text NOT NULL,
    embedding    vector(384) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS leave_balances (
    user_id text PRIMARY KEY,
    days    numeric NOT NULL CHECK (days >= 0)
);

CREATE TABLE IF NOT EXISTS leave_requests (
    id         serial PRIMARY KEY,
    user_id    text NOT NULL,
    start_date date NOT NULL,
    end_date   date NOT NULL,
    reason     text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS tickets (
    id         serial PRIMARY KEY,
    user_id    text NOT NULL,
    title      text NOT NULL,
    body       text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS pending_actions (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    text NOT NULL,
    tool       text NOT NULL,
    args       jsonb NOT NULL,
    status     text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS response_cache (
    key        text PRIMARY KEY,
    response   jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
