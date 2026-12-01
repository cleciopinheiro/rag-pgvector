"""HTTP API (FastAPI). Run with `ragsearch serve` and open http://localhost:8000/docs."""

from contextlib import asynccontextmanager
from typing import Annotated

import anthropic
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, get_settings
from .db import connect, init_schema, make_pool
from .embeddings import Embedder, SentenceTransformerEmbedder
from .ingest import delete_document, ingest_document, list_documents
from .loaders import UnsupportedFileError
from .rag import MissingCredentialsError, answer_question
from .search import Mode, search


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid"


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    claude: anthropic.Anthropic | None = None,
) -> FastAPI:
    """App factory. Tests pass a fake embedder/client; production builds the real ones."""
    settings = settings or get_settings()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["embedder"] = embedder or SentenceTransformerEmbedder(settings.embedding_model)
        with connect(settings.database_url) as conn:
            init_schema(conn, state["embedder"].dimension, settings.fts_config)
        pool = make_pool(settings.database_url)
        pool.open(wait=True)
        state["pool"] = pool
        yield
        pool.close()

    app = FastAPI(
        title="ragsearch",
        version=__version__,
        description="Semantic search and RAG over your documents with PostgreSQL + pgvector.",
        lifespan=lifespan,
    )

    def get_conn():
        with state["pool"].connection() as conn:
            yield conn

    Conn = Annotated[object, Depends(get_conn)]

    @app.get("/health")
    def health(conn: Conn) -> dict:
        conn.execute("SELECT 1")
        return {"status": "ok", "version": __version__}

    @app.get("/documents")
    def documents(conn: Conn) -> list[dict]:
        return list_documents(conn)

    @app.post("/documents", status_code=201)
    def upload(conn: Conn, files: Annotated[list[UploadFile], File()]) -> list[dict]:
        # Sync on purpose: embedding is CPU-bound, so FastAPI runs it in a worker thread.
        results = []
        for upload_file in files:
            data = upload_file.file.read()
            try:
                result = ingest_document(
                    conn,
                    state["embedder"],
                    upload_file.filename or "upload.txt",
                    data,
                    settings.chunk_size,
                    settings.chunk_overlap,
                )
            except UnsupportedFileError as exc:
                raise HTTPException(status_code=415, detail=str(exc)) from exc
            results.append(result.__dict__)
        return results

    @app.delete("/documents/{source:path}", status_code=204)
    def remove(source: str, conn: Conn) -> None:
        if not delete_document(conn, source):
            raise HTTPException(status_code=404, detail="document not found")

    @app.get("/search")
    def search_endpoint(
        conn: Conn,
        q: str = Query(min_length=1, max_length=2000),
        k: int = Query(default=5, ge=1, le=50),
        mode: Mode = "hybrid",
    ) -> list[dict]:
        results = search(conn, state["embedder"], q, k, mode, settings.fts_config)
        return [r.to_dict() for r in results]

    @app.post("/ask")
    def ask(body: AskRequest, conn: Conn) -> dict:
        results = search(
            conn, state["embedder"], body.question, body.k, body.mode, settings.fts_config
        )
        try:
            client = claude or anthropic.Anthropic()
            answer = answer_question(
                client,
                body.question,
                results,
                settings.claude_model,
                settings.claude_effort,
                settings.claude_max_tokens,
            )
        except MissingCredentialsError as exc:
            raise HTTPException(503, str(exc)) from exc
        except anthropic.AuthenticationError as exc:
            raise HTTPException(503, "Claude API key missing or invalid") from exc
        except anthropic.RateLimitError as exc:
            raise HTTPException(429, "Claude API rate limit reached, try again") from exc
        except anthropic.APIStatusError as exc:
            raise HTTPException(502, f"Claude API error: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise HTTPException(502, "Could not reach the Claude API") from exc
        return {
            "answer": answer.answer,
            "citations": [c.__dict__ for c in answer.citations],
            "sources": [r.to_dict() for r in answer.sources],
            "model": answer.model,
            "refused": answer.refused,
        }

    return app
