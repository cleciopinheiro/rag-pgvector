"""Load a file, chunk it, embed the chunks and store them in PostgreSQL."""

import hashlib
from dataclasses import dataclass
from typing import Literal

import psycopg

from .chunking import chunk_sections
from .embeddings import Embedder
from .loaders import load_bytes, title_for

Status = Literal["added", "updated", "unchanged", "empty"]


@dataclass(frozen=True)
class IngestResult:
    source: str
    status: Status
    chunks: int


def ingest_document(
    conn: psycopg.Connection,
    embedder: Embedder,
    source: str,
    data: bytes,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> IngestResult:
    """Idempotent: re-ingesting an unchanged file is a no-op; a changed file is replaced.

    The fingerprint covers the chunking settings too, so changing them re-processes files.
    """
    settings_key = f"{chunk_size}:{chunk_overlap}:{getattr(embedder, 'name', '')}".encode()
    digest = hashlib.sha256(data + b"\0" + settings_key).hexdigest()
    existing = conn.execute(
        "SELECT id, sha256 FROM documents WHERE source = %s", (source,)
    ).fetchone()
    if existing and existing[1] == digest:
        count = conn.execute(
            "SELECT count(*) FROM chunks WHERE document_id = %s", (existing[0],)
        ).fetchone()[0]
        return IngestResult(source, "unchanged", count)

    sections = load_bytes(data, source)
    chunks = chunk_sections(sections, chunk_size, chunk_overlap)
    if not chunks:
        return IngestResult(source, "empty", 0)

    vectors = embedder.embed_documents([c.content for c in chunks])

    with conn.transaction():
        document_id = conn.execute(
            """
            INSERT INTO documents (source, title, sha256) VALUES (%s, %s, %s)
            ON CONFLICT (source) DO UPDATE
                SET title = EXCLUDED.title, sha256 = EXCLUDED.sha256, created_at = now()
            RETURNING id
            """,
            (source, title_for(sections, source), digest),
        ).fetchone()[0]
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (document_id, chunk_index, page, content, embedding)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (document_id, c.index, c.page, c.content, v)
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
    return IngestResult(source, "updated" if existing else "added", len(chunks))


def delete_document(conn: psycopg.Connection, source: str) -> bool:
    with conn.transaction():
        cur = conn.execute("DELETE FROM documents WHERE source = %s", (source,))
    return cur.rowcount > 0


def list_documents(conn: psycopg.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT d.source, d.title, count(c.id), d.created_at
        FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
        GROUP BY d.id ORDER BY d.source
        """
    ).fetchall()
    return [
        {"source": s, "title": t, "chunks": n, "ingested_at": ts.isoformat()}
        for s, t, n, ts in rows
    ]
