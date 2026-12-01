"""Semantic, keyword and hybrid (Reciprocal Rank Fusion) search over stored chunks."""

import re
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import psycopg

from .embeddings import Embedder

Mode = Literal["semantic", "keyword", "hybrid"]

# Postgres' ts_rank has no IDF, so very common words would dominate an OR query.
_STOPWORDS = {
    # pt
    "a", "o", "as", "os", "de", "da", "do", "das", "dos", "e", "em", "no", "na", "nos", "nas",
    "um", "uma", "que", "para", "por", "com", "como", "se", "ao", "aos", "ou", "qual", "quais",
    "é", "são", "ser", "mais", "sobre", "isso", "este", "esta", "eu", "meu", "minha",
    # en
    "the", "an", "of", "and", "to", "in", "on", "is", "are", "for", "with", "what", "how",
    "which", "does", "it", "this", "that", "be", "by", "or", "my",
}  # fmt: skip


@dataclass
class SearchResult:
    chunk_id: int
    content: str
    source: str
    title: str
    page: int | None
    chunk_index: int
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _row_to_result(row: tuple, score: float) -> SearchResult:
    return SearchResult(*row, score=float(score))


def keyword_terms(query: str) -> list[str]:
    """Lower-cased, de-duplicated words of the query without stopwords."""
    seen: dict[str, None] = {}
    for word in re.findall(r"\w+", query.lower()):
        if len(word) > 1 and word not in _STOPWORDS:
            seen.setdefault(word, None)
    return list(seen)


def semantic_search(
    conn: psycopg.Connection, query_vector: np.ndarray, k: int
) -> list[SearchResult]:
    """Nearest neighbours by cosine distance (uses the HNSW index). Score = cosine similarity."""
    rows = conn.execute(
        """
        SELECT c.id, c.content, d.source, d.title, c.page, c.chunk_index,
               c.embedding <=> %(v)s AS distance
        FROM chunks c JOIN documents d ON d.id = c.document_id
        ORDER BY distance LIMIT %(k)s
        """,
        {"v": query_vector, "k": k},
    ).fetchall()
    return [_row_to_result(r[:-1], 1.0 - r[-1]) for r in rows]


def keyword_search(
    conn: psycopg.Connection, query: str, k: int, fts_config: str = "simple"
) -> list[SearchResult]:
    """Full-text search matching ANY of the query's terms, ranked by ts_rank_cd."""
    terms = keyword_terms(query)
    if not terms:
        return []
    rows = conn.execute(
        """
        SELECT c.id, c.content, d.source, d.title, c.page, c.chunk_index,
               ts_rank_cd(c.tsv, q) AS rank
        FROM chunks c
        JOIN documents d ON d.id = c.document_id,
             to_tsquery(%(cfg)s::regconfig, %(q)s) q
        WHERE c.tsv @@ q
        ORDER BY rank DESC LIMIT %(k)s
        """,
        {"cfg": fts_config, "q": " | ".join(terms), "k": k},
    ).fetchall()
    return [_row_to_result(r[:-1], r[-1]) for r in rows]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Combine ranked id lists: score(id) = sum(1 / (k + rank)), rank starting at 1.

    RRF only uses positions, so it merges scores on different scales (cosine similarity
    vs. ts_rank) without any normalisation.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def search(
    conn: psycopg.Connection,
    embedder: Embedder,
    query: str,
    k: int = 5,
    mode: Mode = "hybrid",
    fts_config: str = "simple",
) -> list[SearchResult]:
    if mode == "keyword":
        return keyword_search(conn, query, k, fts_config)
    semantic = semantic_search(
        conn, embedder.embed_query(query), k if mode == "semantic" else k * 4
    )
    if mode == "semantic":
        return semantic

    keyword = keyword_search(conn, query, k * 4, fts_config)
    fused = reciprocal_rank_fusion([[r.chunk_id for r in semantic], [r.chunk_id for r in keyword]])
    by_id = {r.chunk_id: r for r in keyword} | {r.chunk_id: r for r in semantic}
    best = sorted(fused, key=fused.__getitem__, reverse=True)[:k]
    return [SearchResult(**{**by_id[i].to_dict(), "score": round(fused[i], 6)}) for i in best]
