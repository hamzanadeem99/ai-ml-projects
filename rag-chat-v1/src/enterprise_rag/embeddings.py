"""Embedding providers behind one small interface.

* ``fastembed``  local ONNX models (no API cost, documents never leave your infrastructure).
* ``openai``     OpenAI or any OpenAI-compatible embeddings endpoint.
* ``hash``       deterministic bag-of-words hashing. For tests and offline smoke runs only;
                 retrieval quality is far below a real model.

All embedders return L2-normalised float32 vectors, so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from .config import ConfigError, Settings
from .text import tokenize


class Embedder(Protocol):
    name: str  # stored in the index; a different name invalidates cached vectors

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash:{dim}"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            h = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return l2_normalize(np.stack([self._embed(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._embed(text))


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # imported lazily: heavy and optional at test time

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = list(self._model.passage_embed(list(texts)))
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32))


class OpenAIEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str | None = None,
        batch_size: int = 96,
        timeout: float = 60.0,
        max_retries: int = 4,
        http_client=None,
    ):
        import openai

        self.name = f"openai:{model}"
        self.model = model
        self.batch_size = batch_size
        self._client = openai.OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries, http_client=http_client
        )

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = self._client.embeddings.create(model=self.model, input=batch)
            rows.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return l2_normalize(np.asarray(rows, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def build_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider
    model = settings.resolved_embedding_model
    if provider == "hash":
        return HashEmbedder(dim=int(model))
    if provider == "fastembed":
        return FastEmbedEmbedder(model)
    key = settings.openai_api_key
    if key is None:
        raise ConfigError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY")
    return OpenAIEmbedder(
        key.get_secret_value(),
        model,
        base_url=settings.openai_base_url,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
