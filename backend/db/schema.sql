-- DocuRAG database schema (PostgreSQL + pgvector).
-- Runs automatically the first time the database container starts.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID,  -- becomes NOT NULL + foreign key when auth is added
    filename        TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    chunk_size      INTEGER NOT NULL,
    chunk_overlap   INTEGER NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (chunk_size > 0),
    CHECK (chunk_overlap >= 0 AND chunk_overlap < chunk_size)
);

CREATE INDEX documents_user_id_idx ON documents (user_id);

CREATE TABLE chunks (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page        INTEGER NOT NULL CHECK (page >= 1),
    text        TEXT NOT NULL,
    embedding   vector(384) NOT NULL,
    UNIQUE (document_id, chunk_index)
);