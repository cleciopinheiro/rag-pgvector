"""Embedding models. The `Embedder` protocol keeps the rest of the code (and tests)
independent of sentence-transformers."""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Local embeddings with sentence-transformers.

    E5 models are trained with "query: " / "passage: " prefixes; using them noticeably
    improves retrieval quality, so they are added automatically for e5 models.
    """

    def __init__(self, model_name: str, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # heavy import, load lazily

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name
        self.batch_size = batch_size
        get_dim = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension  # sentence-transformers < 5.x
        )
        self.dimension = get_dim()
        self._e5 = "e5" in model_name.lower()

    def _encode(self, texts: list[str]) -> list[np.ndarray]:
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return list(vectors.astype(np.float32))

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        prefix = "passage: " if self._e5 else ""
        return self._encode([prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        prefix = "query: " if self._e5 else ""
        return self._encode([prefix + text])[0]
