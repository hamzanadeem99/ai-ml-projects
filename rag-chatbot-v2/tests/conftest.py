from __future__ import annotations

from pathlib import Path

import pytest

from enterprise_rag.chunking import chunk_corpus
from enterprise_rag.config import Settings
from enterprise_rag.embeddings import HashEmbedder
from enterprise_rag.index import HybridIndex
from enterprise_rag.loaders import load_documents
from enterprise_rag.pipeline import RAGPipeline
from enterprise_rag.rerank import NoopReranker

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "docs"
GOLDEN_PATH = ROOT / "data" / "eval" / "golden_set.jsonl"


@pytest.fixture(scope="session", autouse=True)
def _hermetic_environment():
    """Tests must not depend on, or be influenced by, the developer's shell or real credentials."""
    patch = pytest.MonkeyPatch()
    for name in Settings.model_fields:
        patch.delenv(name.upper(), raising=False)
    yield
    patch.undo()


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(_env_file=None, embedding_provider="hash", reranker_provider="none")


@pytest.fixture(scope="session")
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture(scope="session")
def chunks(settings):
    return chunk_corpus(load_documents(DOCS_DIR), settings.chunk_words, settings.chunk_overlap_words)


@pytest.fixture(scope="session")
def index(chunks, embedder) -> HybridIndex:
    built, _ = HybridIndex.build(chunks, embedder)
    return built


@pytest.fixture
def make_pipeline(settings, index, embedder):
    def factory(llm, reranker=None, **overrides) -> RAGPipeline:
        active = settings.model_copy(update=overrides) if overrides else settings
        return RAGPipeline(active, index, embedder, reranker or NoopReranker(), llm)

    return factory


@pytest.fixture
def make_env(settings, index, embedder):
    from tests.agent_helpers import build_env

    def factory(llm=None, **overrides):
        return build_env(settings, index, embedder, llm, **overrides)

    return factory
