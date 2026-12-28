"""Wiring: build a ready-to-use pipeline from settings."""

from __future__ import annotations

from .config import ConfigError, Settings
from .embeddings import build_embedder
from .index import HybridIndex
from .llm import build_llm
from .pipeline import RAGPipeline
from .rerank import build_reranker


def load_pipeline(settings: Settings, *, with_llm: bool = True) -> RAGPipeline:
    """Load the saved index and construct every component from ``settings``.

    ``with_llm=False`` is used for retrieval-only evaluation and threshold calibration, which
    need no API key for generation.
    """
    index = HybridIndex.load(settings.index_dir)
    embedder = build_embedder(settings)
    if index.meta.embedder != embedder.name:
        raise ConfigError(
            f"The index was built with '{index.meta.embedder}' but the current configuration uses "
            f"'{embedder.name}'. Fix EMBEDDING_PROVIDER / EMBEDDING_MODEL or run `rag ingest --full`."
        )
    llm = build_llm(settings) if with_llm else None
    return RAGPipeline(settings, index, embedder, build_reranker(settings), llm)
