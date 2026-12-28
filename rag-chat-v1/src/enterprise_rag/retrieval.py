"""Hybrid retrieval: keyword (BM25) + semantic (dense) search fused with Reciprocal Rank Fusion.

RRF scores a document by ``sum(weight / (k + rank))`` over every ranking it appears in. It needs
no score normalisation (BM25 scores and cosine similarities live on different scales) and is
robust: a chunk that both retrievers like beats a chunk only one of them loves.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence

from .embeddings import Embedder
from .index import HybridIndex
from .schemas import Hit


def rrf_fuse(
    rankings: Sequence[Sequence[int]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> dict[int, float]:
    """Fuse several best-first rankings of item ids into one score per item."""
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    scores: dict[int, float] = defaultdict(float)
    for weight, ranking in zip(weights, rankings, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] += weight / (k + rank)
    return dict(scores)


class HybridRetriever:
    def __init__(
        self,
        index: HybridIndex,
        embedder: Embedder,
        *,
        bm25_top_k: int = 30,
        dense_top_k: int = 30,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ):
        self.index = index
        self.embedder = embedder
        self.bm25_top_k = bm25_top_k
        self.dense_top_k = dense_top_k
        self.rrf_k = rrf_k
        self.weights = (bm25_weight, dense_weight)

    def retrieve(self, query: str, groups: Collection[str], limit: int) -> list[Hit]:
        """Return up to ``limit`` fused candidates the principal is allowed to see."""
        mask = self.index.allowed_mask(groups)
        bm25 = self.index.search_bm25(query, self.bm25_top_k, mask)
        dense = self.index.search_dense(self.embedder.embed_query(query), self.dense_top_k, mask)

        fused = rrf_fuse([[i for i, _ in bm25], [i for i, _ in dense]], self.rrf_k, self.weights)
        hits: dict[int, Hit] = {i: Hit(chunk=self.index.chunks[i], rrf_score=s) for i, s in fused.items()}
        for rank, (i, score) in enumerate(bm25, start=1):
            hits[i].bm25_rank, hits[i].bm25_score = rank, score
        for rank, (i, score) in enumerate(dense, start=1):
            hits[i].dense_rank, hits[i].dense_score = rank, score

        ordered = sorted(hits.values(), key=lambda h: (-h.rrf_score, -(h.dense_score or 0.0)))
        return ordered[:limit]
