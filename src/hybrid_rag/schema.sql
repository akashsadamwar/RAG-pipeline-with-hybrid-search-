CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

CREATE TABLE IF NOT EXISTS documents (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id    bigint NOT NULL,
  source_uri   text NOT NULL,
  title        text NOT NULL,
  content_hash text NOT NULL,
  updated_at   timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, source_uri)
);

CREATE TABLE IF NOT EXISTS chunks (
  id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  document_id     bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  tenant_id       bigint NOT NULL,
  ordinal         int NOT NULL,
  heading_path    text NOT NULL DEFAULT '',
  content         text NOT NULL,
  search_text     text GENERATED ALWAYS AS (heading_path || E'\n' || content) STORED,
  embedding       halfvec(1024) NOT NULL,
  embedding_model text NOT NULL,
  UNIQUE (document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS chunks_tenant ON chunks (tenant_id);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding halfvec_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_bm25 ON chunks USING bm25 (search_text)
  WITH (text_config = 'english');

CREATE TABLE IF NOT EXISTS reports (
  id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id  bigint NOT NULL,
  question   text NOT NULL,
  answer     text NOT NULL,
  comment    text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now(),
  used_at    timestamptz  -- when it became a golden question
);
