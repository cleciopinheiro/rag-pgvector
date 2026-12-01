"""Database schema and connection helpers (PostgreSQL + pgvector)."""

import re
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

_IDENTIFIER = re.compile(r"^[a-z_]+$")


def schema_sql(dimension: int, fts_config: str) -> str:
    # Both values are interpolated into DDL, so validate them strictly.
    if not isinstance(dimension, int) or not 0 < dimension <= 16000:
        raise ValueError(f"invalid embedding dimension: {dimension!r}")
    if not _IDENTIFIER.match(fts_config):
        raise ValueError(f"invalid text search config: {fts_config!r}")
    return f"""
CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT NOT NULL UNIQUE,
    title       TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    page         INT,
    content      TEXT NOT NULL,
    embedding    vector({dimension}) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('{fts_config}', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

-- Approximate nearest-neighbour index for cosine distance (<=>).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Full-text index for the keyword half of hybrid search.
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
"""


def init_schema(conn: psycopg.Connection, dimension: int, fts_config: str) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    with conn.transaction():
        conn.execute(schema_sql(dimension, fts_config))


@contextmanager
def connect(database_url: str) -> Iterator[psycopg.Connection]:
    """A single autocommit connection with the vector extension ensured and the type registered.

    Autocommit means each statement commits on its own and `conn.transaction()` blocks are
    real transactions (one per ingested document).
    """
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        yield conn


def make_pool(database_url: str) -> ConnectionPool:
    """Connection pool for the API. Call `init_schema` before opening it."""
    return ConnectionPool(
        database_url,
        configure=register_vector,
        kwargs={"autocommit": True},
        open=False,
        min_size=1,
    )
