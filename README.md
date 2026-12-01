# rag-pgvector

[![CI](https://github.com/cleciopinheiro/rag-pgvector/actions/workflows/ci.yml/badge.svg)](https://github.com/cleciopinheiro/rag-pgvector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Busca semântica e RAG (Retrieval-Augmented Generation) sobre os seus próprios documentos**,
com PostgreSQL + [pgvector](https://github.com/pgvector/pgvector), embeddings locais
multilíngues e o [Claude](https://platform.claude.com) para gerar respostas com citações.

🇺🇸 [Read in English](README.en.md)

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

O comando `ragsearch ask "..."` envia os trechos mais relevantes ao Claude e mostra a resposta
seguida das passagens exatas que ele citou (arquivo e página).

## Funcionalidades

- **Ingestão** de arquivos Markdown, texto e PDF (o número da página do PDF é mantido nas
  citações).
- **Chunking que respeita a estrutura do texto**: agrupa parágrafos inteiros, divide por frases
  quando necessário e usa sobreposição (overlap) entre os chunks.
- **Embeddings locais** com `intfloat/multilingual-e5-small` (384 dimensões, roda na CPU,
  gratuito, funciona em português e inglês). Ingestão e busca não precisam de chave de API.
- **Busca híbrida**: similaridade de cosseno no pgvector (índice HNSW) + full-text search do
  PostgreSQL (índice GIN), combinadas com **Reciprocal Rank Fusion**. Também há os modos
  `semantic` e `keyword`.
- **Respostas fundamentadas com citações**: os chunks recuperados são enviados ao Claude como
  documentos citáveis, e cada resposta traz o trecho exato (arquivo e página) de onde veio.
- **Ingestão idempotente**: arquivos sem mudança são ignorados (SHA-256); arquivos alterados
  são substituídos de forma atômica, em uma única transação.
- **API HTTP com FastAPI** (documentação OpenAPI automática) e **CLI**.
- Testes (unitários + integração com Postgres real), Ruff, CI no GitHub Actions e Docker Compose.

## Arquitetura

```mermaid
flowchart LR
    subgraph Ingestão
        F[".md / .txt / .pdf"] --> L[Loader] --> C[Chunker] --> E1[Embedder<br/>multilingual-e5]
    end
    E1 --> DB[("PostgreSQL<br/>pgvector · HNSW<br/>tsvector · GIN")]
    subgraph Consulta
        Q[Pergunta] --> E2[Embedder]
        E2 --> S[Busca semântica]
        Q --> K[Busca por palavras-chave]
        S --> R[Fusão RRF]
        K --> R
    end
    DB --> S
    DB --> K
    R --> G["Claude<br/>(documentos + citações)"] --> A[Resposta com fontes]
```

```text
src/ragsearch/
├── loaders.py     lê .md/.txt/.pdf e devolve seções (texto, página)
├── chunking.py    divide o texto por parágrafos/frases, com overlap
├── embeddings.py  embedder com sentence-transformers (prefixos query/passage do e5)
├── db.py          schema: documents, chunks(vector, tsvector), índices HNSW + GIN
├── ingest.py      hash → chunks → embeddings → banco (uma transação por documento)
├── search.py      busca semântica, por palavras-chave e híbrida (RRF)
├── rag.py         chamada ao Claude com blocos de documento citáveis
├── api.py         aplicação FastAPI
└── cli.py         CLI com Typer
```

## Início rápido

Requisitos: [Docker](https://docs.docker.com/get-docker/) e
[uv](https://docs.astral.sh/uv/) (Python 3.11+).

```bash
git clone https://github.com/cleciopinheiro/rag-pgvector.git
cd rag-pgvector

docker compose up -d db          # PostgreSQL 17 + pgvector em localhost:5432
uv sync                          # instala as dependências (PyTorch só para CPU)

uv run ragsearch ingest data/sample          # a 1ª execução baixa o modelo de embeddings (~470 MB)
uv run ragsearch search "índice HNSW"
uv run ragsearch search "como combinar busca vetorial e full-text" --mode hybrid
```

Para gerar respostas, configure uma [chave da API da Anthropic](https://platform.claude.com).
Copie `.env.example` para `.env` e preencha `ANTHROPIC_API_KEY`, ou exporte a variável:

```bash
export ANTHROPIC_API_KEY=sk-ant-...              # no PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
uv run ragsearch ask "Qual a diferença entre RAG e fine-tuning?"
```

Para indexar os seus próprios arquivos: `uv run ragsearch ingest caminho/da/pasta`.

### API HTTP

```bash
uv run ragsearch serve           # http://localhost:8000/docs
```

| Método | Rota | Descrição |
| --- | --- | --- |
| `GET` | `/health` | Verificação de saúde |
| `POST` | `/documents` | Envia e indexa arquivos (multipart, campo `files`) |
| `GET` | `/documents` | Lista os documentos indexados |
| `DELETE` | `/documents/{source}` | Remove um documento e seus chunks |
| `GET` | `/search?q=...&k=5&mode=hybrid` | Busca (não precisa de chave de API) |
| `POST` | `/ask` | `{"question": "...", "k": 5}` → resposta, citações e fontes |

```bash
curl -F "files=@data/sample/pgvector.md" http://localhost:8000/documents
curl "http://localhost:8000/search?q=HNSW&k=3"
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Quando usar IVFFlat?"}'
```

Ou rode tudo em containers: `docker compose --profile app up --build`.

## Configuração

Todas as configurações vêm de variáveis de ambiente (ou do arquivo `.env`); veja
[.env.example](.env.example).

| Variável | Padrão | |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://rag:rag@localhost:5432/rag` | |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Mudar a dimensão exige um banco novo |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Em caracteres |
| `FTS_CONFIG` | `simple` | `portuguese` / `english` adicionam stemming |
| `ANTHROPIC_API_KEY` | — | Só para o `ask` |
| `CLAUDE_MODEL` | `claude-opus-5-5` | |
| `CLAUDE_EFFORT` | `medium` | `low` é mais barato e rápido para perguntas simples |

## Decisões de arquitetura

- **pgvector em vez de um banco vetorial dedicado.** Os vetores ficam junto dos dados da
  aplicação, com transações, backups e joins em SQL. Para até milhões de chunks, é mais do que
  suficiente.
- **HNSW em vez de IVFFlat.** Melhor equilíbrio entre velocidade e qualidade de recuperação,
  pode ser criado com a tabela vazia e não piora conforme novos dados chegam.
- **Busca híbrida com RRF.** Embeddings entendem o significado, mas erram termos exatos
  (siglas, códigos, versões); a busca full-text é o oposto. O RRF combina os dois rankings
  usando só a posição de cada resultado, então não é preciso normalizar notas.
- **Embeddings locais.** Qualquer pessoa pode clonar e rodar o projeto de graça, e os
  documentos não saem da máquina durante a ingestão e a busca. O protocolo `Embedder` torna
  simples trocar por um modelo via API.
- **Citações via blocos de documento.** Cada chunk é enviado ao Claude como um `document` com
  citações ativadas. Assim, os trechos citados são extraídos pela própria API e associados ao
  arquivo e à página, em vez de pedir ao modelo que formate as referências.

## Desenvolvimento

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest                                    # testes unitários (sem banco)

# os testes de integração usam o banco separado rag_test, criado pelo docker compose
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag_test uv run pytest
```

Os testes usam um embedder falso determinístico e um cliente falso do Claude, então não
precisam baixar o modelo nem de chave de API.

## Próximos passos

- Re-ranking com um cross-encoder
- Avaliação da recuperação (recall@k / MRR) com um conjunto de perguntas rotuladas
- Respostas em streaming (Server-Sent Events)
- Filtros por metadados (fonte, tags, data)

## Licença

[MIT](LICENSE)
