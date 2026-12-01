"""End-to-end tests against a real PostgreSQL + pgvector (a dedicated test database:
the tables are dropped and recreated). Run with:

    TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag_test uv run pytest
"""

from pathlib import Path

import pytest
from conftest import FakeClaude, citation, text_block
from fastapi.testclient import TestClient

from ragsearch.api import create_app
from ragsearch.config import Settings
from ragsearch.db import connect, init_schema
from ragsearch.ingest import delete_document, ingest_document, list_documents
from ragsearch.search import search

pytestmark = pytest.mark.integration

SAMPLE = Path(__file__).parent.parent / "data" / "sample"


@pytest.fixture
def conn(database_url, fake_embedder):
    with connect(database_url) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents")
        init_schema(conn, fake_embedder.dimension, "simple")
        yield conn


@pytest.fixture
def loaded(conn, fake_embedder):
    for file in sorted(SAMPLE.glob("*.md")):
        ingest_document(conn, fake_embedder, file.name, file.read_bytes(), 600, 80)
    return conn


def test_ingest_is_idempotent_and_replaces_changed_files(conn, fake_embedder):
    data = (SAMPLE / "pgvector.md").read_bytes()
    first = ingest_document(conn, fake_embedder, "pgvector.md", data, 600, 80)
    again = ingest_document(conn, fake_embedder, "pgvector.md", data, 600, 80)
    changed = ingest_document(conn, fake_embedder, "pgvector.md", b"# New\n\nShort.", 600, 80)

    assert first.status == "added" and first.chunks > 1
    assert (again.status, again.chunks) == ("unchanged", first.chunks)
    assert (changed.status, changed.chunks) == ("updated", 1)
    assert list_documents(conn)[0]["title"] == "New"


def test_delete_cascades_to_chunks(loaded):
    assert delete_document(loaded, "pgvector.md")
    assert not delete_document(loaded, "pgvector.md")
    sources = loaded.execute(
        "SELECT DISTINCT d.source FROM chunks c JOIN documents d ON d.id = c.document_id"
    ).fetchall()
    assert ("pgvector.md",) not in sources


@pytest.mark.parametrize("mode", ["semantic", "keyword", "hybrid"])
def test_search_finds_the_relevant_document(loaded, fake_embedder, mode):
    results = search(loaded, fake_embedder, "índice HNSW ef_search", k=3, mode=mode)
    assert results, mode
    assert results[0].source == "pgvector.md"


def test_api_end_to_end(database_url, fake_embedder):
    with connect(database_url) as c:
        c.execute("DROP TABLE IF EXISTS chunks, documents")
    claude = FakeClaude(
        type(
            "R",
            (),
            {
                "stop_reason": "end_turn",
                "model": "claude-opus-5-5",
                "content": [text_block("Use HNSW.", [citation(0, "HNSW")])],
            },
        )()
    )
    settings = Settings(database_url=database_url, chunk_size=600, chunk_overlap=80)
    with TestClient(create_app(settings, fake_embedder, claude)) as client:
        assert client.get("/health").json()["status"] == "ok"

        files = [
            ("files", (p.name, p.read_bytes(), "text/markdown"))
            for p in sorted(SAMPLE.glob("*.md"))
        ]
        uploaded = client.post("/documents", files=files)
        assert uploaded.status_code == 201
        assert {r["status"] for r in uploaded.json()} == {"added"}

        bad = client.post("/documents", files=[("files", ("x.png", b"x", "image/png"))])
        assert bad.status_code == 415

        hits = client.get("/search", params={"q": "HNSW ef_search", "k": 2}).json()
        assert hits[0]["source"] == "pgvector.md"

        ask = client.post("/ask", json={"question": "Qual índice usar?"}).json()
        assert ask["answer"] == "Use HNSW."
        assert ask["citations"][0]["cited_text"] == "HNSW"

        assert client.delete("/documents/pgvector.md").status_code == 204
        assert client.delete("/documents/pgvector.md").status_code == 404
