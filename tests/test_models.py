"""FastEmbed wrappers: contract checks against the real classes, behaviour checks against fakes.

The real models need a download that is not available in every environment (CI sandboxes, air-gapped
builds), so behaviour is verified with fakes shaped exactly like the real methods.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from enterprise_rag.embeddings import FastEmbedEmbedder
from enterprise_rag.rerank import FastEmbedReranker, NoopReranker, sigmoid
from enterprise_rag.schemas import Chunk, Hit


def hit(text: str, dense: float | None = None) -> Hit:
    return Hit(Chunk(f"d#{text}", "d.md", "Title", "Section", None, text, ("all",), text), dense_score=dense)


def test_fastembed_methods_still_have_the_signatures_the_wrappers_rely_on():
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    assert "texts" in inspect.signature(TextEmbedding.passage_embed).parameters
    assert "query" in inspect.signature(TextEmbedding.query_embed).parameters
    assert list(inspect.signature(TextCrossEncoder.rerank).parameters)[1:3] == ["query", "documents"]


def test_embedder_adapts_generator_outputs_and_normalises(monkeypatch):
    class FakeTextEmbedding:
        def __init__(self, model_name):
            self.model_name = model_name

        def passage_embed(self, texts, **kwargs):
            return (np.array([3.0, 4.0]) for _ in texts)  # generators, like the real class

        def query_embed(self, query, **kwargs):
            yield np.array([0.0, 2.0])

    monkeypatch.setattr("fastembed.TextEmbedding", FakeTextEmbedding)
    embedder = FastEmbedEmbedder("some/model")
    assert embedder.name == "fastembed:some/model"
    assert np.allclose(embedder.embed_documents(["a", "b"]), [[0.6, 0.8], [0.6, 0.8]])
    assert np.allclose(embedder.embed_query("q"), [0.0, 1.0])


def test_reranker_orders_by_raw_score_and_exposes_a_probability(monkeypatch):
    seen = {}

    class FakeCrossEncoder:
        def __init__(self, model_name):
            pass

        def rerank(self, query, documents, batch_size=64, **kwargs):
            seen["query"], seen["documents"] = query, list(documents)
            return iter([-2.0, 3.0, 0.5])

    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", FakeCrossEncoder)
    reranker = FastEmbedReranker("some/reranker")
    ranked = reranker.rerank("the query", [hit("low"), hit("high"), hit("mid")], top_n=2)

    assert [h.chunk.text for h in ranked] == ["high", "mid"]
    assert ranked[0].rerank_score == 3.0 and ranked[0].confidence == pytest.approx(sigmoid(3.0))
    assert seen["query"] == "the query"
    assert seen["documents"][0] == "Title > Section\nlow"  # the reranker sees the title/section header too


def test_reranker_handles_no_candidates(monkeypatch):
    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", lambda model_name: None)
    assert FastEmbedReranker("m").rerank("q", [], top_n=3) == []


def test_sigmoid_is_stable_at_the_extremes():
    assert sigmoid(0.0) == 0.5
    assert sigmoid(1000.0) == 1.0 and sigmoid(-1000.0) == 0.0
    assert math.isclose(sigmoid(2.0) + sigmoid(-2.0), 1.0)


def test_noop_reranker_falls_back_to_dense_similarity():
    ranked = NoopReranker().rerank("q", [hit("a", 0.8), hit("b", None), hit("c", 0.1)], top_n=2)
    assert [h.confidence for h in ranked] == [0.8, 0.0]
