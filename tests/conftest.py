import hashlib
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: no model download, texts sharing
    words get similar vectors. Good enough to exercise the pipeline in tests."""

    dimension = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dimension, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v + 1e-3

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeClaude:
    """Mimics `anthropic.Anthropic().beta.messages.create` with a canned response."""

    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def text_block(text, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations)


def citation(document_index, cited_text):
    return SimpleNamespace(
        type="char_location", document_index=document_index, cited_text=cited_text
    )


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def database_url():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_DATABASE_URL to run integration tests (uses a throwaway schema)")
    return url
