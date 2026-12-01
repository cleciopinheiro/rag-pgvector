# rag-pgvector

🇺🇸 [Read in English](README.md)

**Busca semântica e RAG (Retrieval-Augmented Generation) sobre os seus próprios documentos**,
com PostgreSQL + [pgvector](https://github.com/pgvector/pgvector), embeddings locais
multilíngues e [Claude](https://platform.claude.com) para respostas com citações.

## Funcionalidades

- **Ingestão** de arquivos Markdown, texto e PDF (o número da página do PDF é mantido nas citações).
- **Chunking que respeita a estrutura**: agrupa parágrafos inteiros, recorre a frases quando
  necessário e usa sobreposição (overlap) entre chunks.
- **Embeddings locais** com `intfloat/multilingual-e5-small` (384 dimensões, CPU, gratuito,
  funciona em português e inglês). Ingestão e busca não precisam de chave de API.
- **Busca híbrida**: similaridade de cosseno no pgvector (índice HNSW) + full-text search do
  PostgreSQL (índice GIN), combinadas com **Reciprocal Rank Fusion**. Também há os modos
  `semantic` e `keyword`.
- **Respostas fundamentadas com citações**: os chunks recuperados vão para o Claude como
  documentos citáveis, e cada resposta traz o trecho exato (arquivo e página) de onde veio.
- **Ingestão idempotente**: arquivos sem mudança são ignorados (SHA-256); arquivos alterados
  são substituídos em uma única transação.
- **API HTTP com FastAPI** (documentação OpenAPI) e **CLI**.
- Testes (unitários + integração com Postgres real), Ruff, CI no GitHub Actions, Docker Compose.

## Início rápido

Requisitos: [Docker](https://docs.docker.com/get-docker/) e [uv](https://docs.astral.sh/uv/)
(Python 3.11+).

```bash
git clone https://github.com/cleciopinheiro/rag-pgvector.git
cd rag-pgvector

docker compose up -d db          # PostgreSQL 17 + pgvector em localhost:5432
uv sync                          # instala as dependências (PyTorch só CPU)

uv run ragsearch ingest data/sample          # a 1ª execução baixa o modelo (~470 MB)
uv run ragsearch search "índice HNSW"
```

Para gerar respostas, configure uma [chave da API da Anthropic](https://platform.claude.com)
(copie `.env.example` para `.env` ou exporte a variável):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
uv run ragsearch ask "Qual a diferença entre RAG e fine-tuning?"
```

API HTTP: `uv run ragsearch serve` e abra http://localhost:8000/docs. Endpoints, configuração,
decisões de arquitetura e roadmap estão no [README em inglês](README.md).

## Desenvolvimento

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag_test uv run pytest   # com integração
```

## Licença

[MIT](LICENSE)
