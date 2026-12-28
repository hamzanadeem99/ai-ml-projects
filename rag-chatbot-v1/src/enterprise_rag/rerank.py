"""Second-stage reranking with a cross-encoder.

Hybrid retrieval is built for recall; a cross-encoder reads the query and each candidate together
and is much better at precision. Its score is mapped through a sigmoid to a 0-1 *confidence*,
which is what the "I don't know" gate compares against the configured threshold.
"""

from __future__ import annotations

import math
from typing import Protocol

from .config import Settings
from .schemas import Hit


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


class NoopReranker:
    """Keeps the fused order. Confidence falls back to the dense cosine similarity."""

    name = "none"

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        for hit in hits:
            hit.confidence = hit.dense_score if hit.dense_score is not None else 0.0
        return hits[:top_n]


class FastEmbedReranker:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = f"fastembed:{model_name}"
        self._model = TextCrossEncoder(model_name=model_name)

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        if not hits:
            return []
        scores = list(self._model.rerank(query, [h.chunk.index_text() for h in hits]))
        for hit, score in zip(hits, scores, strict=True):
            hit.rerank_score = float(score)
            hit.confidence = sigmoid(float(score))
        return sorted(hits, key=lambda h: h.rerank_score or 0.0, reverse=True)[:top_n]


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker_provider == "none":
        return NoopReranker()
    return FastEmbedReranker(settings.reranker_model)
