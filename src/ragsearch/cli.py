"""Command-line interface: `ragsearch --help`."""

from pathlib import Path
from typing import Annotated

import typer

from .config import get_settings
from .db import connect, init_schema

app = typer.Typer(help="Semantic search and RAG with PostgreSQL + pgvector.", no_args_is_help=True)


def _embedder():
    from .embeddings import SentenceTransformerEmbedder

    typer.secho("Loading embedding model...", fg="bright_black", err=True)
    return SentenceTransformerEmbedder(get_settings().embedding_model)


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(exists=True, help="File or directory to ingest.")],
) -> None:
    """Chunk, embed and store .md, .txt and .pdf files."""
    from .ingest import ingest_document
    from .loaders import iter_files

    settings = get_settings()
    files = iter_files(path)
    if not files:
        raise typer.Exit("No supported files found.")
    embedder = _embedder()
    base = path if path.is_dir() else path.parent
    with connect(settings.database_url) as conn:
        init_schema(conn, embedder.dimension, settings.fts_config)
        for file in files:
            source = file.relative_to(base).as_posix()
            result = ingest_document(
                conn,
                embedder,
                source,
                file.read_bytes(),
                settings.chunk_size,
                settings.chunk_overlap,
            )
            typer.echo(f"{result.status:>9}  {result.chunks:>4} chunks  {source}")


@app.command()
def search(
    query: str,
    k: Annotated[int, typer.Option("--k", "-k", help="Number of results.")] = 5,
    mode: Annotated[str, typer.Option(help="semantic | keyword | hybrid")] = "hybrid",
) -> None:
    """Search the ingested documents (no API key needed)."""
    from .search import search as run_search

    settings = get_settings()
    embedder = _embedder()
    with connect(settings.database_url) as conn:
        results = run_search(conn, embedder, query, k, mode, settings.fts_config)  # type: ignore[arg-type]
    if not results:
        typer.echo("No results.")
    for i, r in enumerate(results, start=1):
        page = f" p.{r.page}" if r.page else ""
        typer.secho(f"\n[{i}] {r.source}{page}  (score {r.score:.4f})", bold=True)
        snippet = r.content if len(r.content) <= 400 else r.content[:400] + "..."
        typer.echo(snippet)


@app.command()
def ask(
    question: str,
    k: Annotated[int, typer.Option("--k", "-k", help="Chunks sent to Claude.")] = 5,
) -> None:
    """Answer a question with Claude, grounded on the retrieved chunks (needs ANTHROPIC_API_KEY)."""
    import anthropic

    from .rag import MissingCredentialsError, answer_question
    from .search import search as run_search

    settings = get_settings()
    embedder = _embedder()
    with connect(settings.database_url) as conn:
        results = run_search(conn, embedder, question, k, "hybrid", settings.fts_config)
    typer.secho("Asking Claude...", fg="bright_black", err=True)
    try:
        answer = answer_question(
            anthropic.Anthropic(),
            question,
            results,
            settings.claude_model,
            settings.claude_effort,
            settings.claude_max_tokens,
        )
    except MissingCredentialsError as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(1) from exc
    except anthropic.APIError as exc:
        typer.secho(f"Claude API error: {exc}", fg="red", err=True)
        raise typer.Exit(1) from exc
    typer.echo("\n" + answer.answer)
    if answer.citations:
        typer.secho("\nSources:", bold=True)
        for c in answer.citations:
            page = f" p.{c.page}" if c.page else ""
            typer.echo(f'  - {c.source}{page}: "{c.cited_text[:160]}"')


@app.command()
def documents() -> None:
    """List ingested documents."""
    from .ingest import list_documents

    with connect(get_settings().database_url) as conn:
        docs = list_documents(conn) if _has_schema(conn) else []
    if not docs:
        typer.echo("No documents yet. Run `ragsearch ingest <path>`.")
    for d in docs:
        typer.echo(f"{d['chunks']:>5} chunks  {d['source']}  ({d['title']})")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start the HTTP API (docs at /docs)."""
    import uvicorn

    uvicorn.run("ragsearch.main:app", host=host, port=port, reload=reload)


def _has_schema(conn) -> bool:
    return conn.execute("SELECT to_regclass('public.documents') IS NOT NULL").fetchone()[0]


if __name__ == "__main__":
    app()
