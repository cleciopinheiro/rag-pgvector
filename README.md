# rag-pgvector

[![CI](https://github.com/cleciopinheiro/rag-pgvector/actions/workflows/ci.yml/badge.svg)](https://github.com/cleciopinheiro/rag-pgvector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Semantic search and RAG (Retrieval-Augmented Generation) over your own documents**, built on
PostgreSQL + [pgvector](https://github.com/pgvector/pgvector), local multilingual embeddings and
[Claude](https://platform.claude.com) for cited answers.

🇧🇷 [Leia em português](README.pt-BR.md)

```text
$ ragsearch search "como combinar busca vetorial e por palavras-chave?" -k 2

[1] busca-hibrida.md  (score 0.0328)
# Busca híbrida e Reciprocal Rank Fusion
A busca semântica é ótima para entender a intenção da pergunta, mas pode falhar em termos
exatos: códigos de produto, siglas, nomes próprios e números de versão. ...

[2] pgvector.md  (score 0.0318)
Os índices aproximados resolvem isso.
O **HNSW** (Hierarchical Navigable Small World) constrói um grafo em camadas. ...
```

`ragsearch ask "..."` sends the top chunks to Claude and prints the answer followed by the
exact passages it cited (file and page).

## Features

- **Ingest** Markdown, text and PDF files (PDF page numbers are kept for citations).
- **Structure-aware chunking**: packs whole paragraphs, falls back to sentences, with overlap.
- **Local embeddings** with `intfloat/multilingual-e5-small` (384-d, CPU, free, works in
  Portuguese and English). No API key needed to ingest or search.
- **Hybrid search**: pgvector cosine similarity (HNSW index) + PostgreSQL full-text search
  (GIN index), merged with **Reciprocal Rank Fusion**. `semantic` and `keyword` modes too.
- **Grounded answers with citations**: retrieved chunks are sent to Claude as citable
  documents, so every answer quotes the exact passage (file and page) it came from.
- **Idempotent ingestion**: unchanged files are skipped (SHA-256); changed files are replaced
  atomically in one transaction.
- **FastAPI** HTTP API with OpenAPI docs, plus a **CLI**.
- Tests (unit + integration against real Postgres), Ruff, GitHub Actions CI, Docker Compose.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        F[".md / .txt / .pdf"] --> L[Loader] --> C[Chunker] --> E1[Embedder<br/>multilingual-e5]
    end
    E1 --> DB[("PostgreSQL<br/>pgvector · HNSW<br/>tsvector · GIN")]
    subgraph Query
        Q[Question] --> E2[Embedder]
        E2 --> S[Semantic search]
        Q --> K[Keyword search]
        S --> R[RRF fusion]
        K --> R
    end
    DB --> S
    DB --> K
    R --> G["Claude<br/>(documents + citations)"] --> A[Answer with sources]
```

```text
src/ragsearch/
├── loaders.py     read .md/.txt/.pdf into (text, page) sections
├── chunking.py    paragraph/sentence-aware splitter with overlap
├── embeddings.py  sentence-transformers embedder (e5 query/passage prefixes)
├── db.py          schema: documents, chunks(vector, tsvector), HNSW + GIN indexes
├── ingest.py      hash → chunk → embed → store (one transaction per document)
├── search.py      semantic, keyword and hybrid (RRF) search
├── rag.py         Claude call with citable document blocks
├── api.py         FastAPI app
└── cli.py         Typer CLI
```

## Quickstart

Requirements: [Docker](https://docs.docker.com/get-docker/) and
[uv](https://docs.astral.sh/uv/) (Python 3.11+).

```bash
git clone https://github.com/cleciopinheiro/rag-pgvector.git
cd rag-pgvector

docker compose up -d db          # PostgreSQL 17 + pgvector on localhost:5432
uv sync                          # install dependencies (CPU-only PyTorch)

uv run ragsearch ingest data/sample          # first run downloads the embedding model (~470 MB)
uv run ragsearch search "índice HNSW"
uv run ragsearch search "como combinar busca vetorial e full-text" --mode hybrid
```

To generate answers, set an [Anthropic API key](https://platform.claude.com) (copy
`.env.example` to `.env` or export the variable):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
uv run ragsearch ask "Qual a diferença entre RAG e fine-tuning?"
```

Ingest your own files with `uv run ragsearch ingest path/to/folder`.

### HTTP API

```bash
uv run ragsearch serve           # http://localhost:8000/docs
```

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `POST` | `/documents` | Upload and ingest files (multipart, field `files`) |
| `GET` | `/documents` | List ingested documents |
| `DELETE` | `/documents/{source}` | Remove a document and its chunks |
| `GET` | `/search?q=...&k=5&mode=hybrid` | Search (no API key needed) |
| `POST` | `/ask` | `{"question": "...", "k": 5}` → answer, citations, sources |

```bash
curl -F "files=@data/sample/pgvector.md" http://localhost:8000/documents
curl "http://localhost:8000/search?q=HNSW&k=3"
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Quando usar IVFFlat?"}'
```

Or run everything in containers: `docker compose --profile app up --build`.

## Configuration

All settings come from environment variables (or `.env`); see [.env.example](.env.example).

| Variable | Default | |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://rag:rag@localhost:5432/rag` | |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Changing the dimension requires a new database |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | In characters |
| `FTS_CONFIG` | `simple` | `portuguese` / `english` add stemming |
| `ANTHROPIC_API_KEY` | — | Only for `ask` |
| `CLAUDE_MODEL` | `claude-opus-5-5` | |
| `CLAUDE_EFFORT` | `medium` | `low` is cheaper and faster for simple Q&A |

## Design decisions

- **pgvector instead of a dedicated vector DB.** Vectors live next to the application data,
  with transactions, backups and SQL joins. For up to millions of chunks it is more than enough.
- **HNSW over IVFFlat.** Better speed/recall trade-off, can be built on an empty table and
  doesn't degrade as data is added.
- **Hybrid search with RRF.** Embeddings understand meaning but miss exact tokens (acronyms,
  codes, versions); full-text search is the opposite. RRF merges both rankings by position
  only, so no score normalisation is needed.
- **Local embeddings.** Anyone can clone and run the project for free, and documents never
  leave the machine during ingestion and search. The `Embedder` protocol makes swapping in an
  API model a small change.
- **Citations via document blocks.** Each chunk is sent to Claude as a `document` with
  citations enabled, so quotes are extracted by the API and mapped back to file and page,
  instead of asking the model to format references itself.

## Development

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest                                    # unit tests (no database needed)

# integration tests use the separate rag_test database created by docker compose
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag_test uv run pytest
```

Tests use a deterministic fake embedder and a fake Claude client, so they need neither a
model download nor an API key.

## Roadmap

- Re-ranking with a cross-encoder
- Retrieval evaluation (recall@k / MRR) on a labelled question set
- Streaming answers (Server-Sent Events)
- Metadata filters (by source, tags, date)

## License

[MIT](LICENSE)
