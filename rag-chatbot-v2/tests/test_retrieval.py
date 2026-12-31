from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from enterprise_rag.bootstrap import load_pipeline
from enterprise_rag.config import ConfigError, Settings
from enterprise_rag.index import HybridIndex, _top_k
from enterprise_rag.retrieval import HybridRetriever, rrf_fuse
from tests.fakes import CountingEmbedder

RESTRICTED = "compensation_bands_confidential.md"

# ---- fusion ----------------------------------------------------------------------------------


def test_rrf_rewards_items_ranked_by_both_retrievers():
    scores = rrf_fuse([[1, 2, 3], [2, 4]], k=60)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[1] == pytest.approx(1 / 61)
    assert max(scores, key=scores.get) == 2


def test_rrf_weights_shift_the_balance():
    equal = rrf_fuse([[1], [2]], k=60)
    weighted = rrf_fuse([[1], [2]], k=60, weights=[1.0, 3.0])
    assert equal[1] == equal[2]
    assert weighted[2] > weighted[1]


def test_rrf_rejects_mismatched_weights():
    with pytest.raises(ValueError):
        rrf_fuse([[1], [2]], weights=[1.0])


def test_top_k_respects_mask_and_k():
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    mask = np.array([True, False, True, True])
    assert [i for i, _ in _top_k(scores, 2, mask)] == [3, 2]
    assert _top_k(scores, 10, np.zeros(4, dtype=bool)) == []


# ---- hybrid retrieval ------------------------------------------------------------------------


def test_exact_identifier_is_found_by_keyword_search(index, embedder):
    hits = HybridRetriever(index, embedder).retrieve("Form EX-12", ["all"], limit=5)
    assert "EX-12" in hits[0].chunk.text
    assert hits[0].bm25_rank == 1


def test_chunk_found_by_both_retrievers_ranks_first(index, embedder):
    hits = HybridRetriever(index, embedder).retrieve("annual leave carry over days", ["all"], limit=10)
    assert hits[0].bm25_rank is not None and hits[0].dense_rank is not None
    assert hits[0].rrf_score >= hits[-1].rrf_score


def test_restricted_documents_need_the_right_group(index, embedder):
    retriever = HybridRetriever(index, embedder)
    for_everyone = retriever.retrieve("salary band L4 senior software engineer", ["all"], limit=20)
    assert RESTRICTED not in {h.chunk.doc_id for h in for_everyone}
    for_hr = retriever.retrieve("salary band L4 senior software engineer", ["all", "hr-admin"], limit=20)
    assert for_hr[0].chunk.doc_id == RESTRICTED


def test_no_visible_chunks_means_no_hits(index, embedder):
    assert HybridRetriever(index, embedder).retrieve("annual leave", ["nobody"], limit=5) == []


def test_allowed_mask_follows_chunk_acl(index):
    mask_all, mask_hr = index.allowed_mask(["all"]), index.allowed_mask(["hr-admin"])
    for chunk, a, h in zip(index.chunks, mask_all, mask_hr, strict=True):
        assert a == ("all" in chunk.acl) and h == ("hr-admin" in chunk.acl)


# ---- building and persistence ----------------------------------------------------------------


def test_incremental_build_only_embeds_changed_chunks(chunks):
    embedder = CountingEmbedder()
    first, stats = HybridIndex.build(chunks, embedder)
    assert stats.embedded == len(chunks) == embedder.embedded

    again, stats = HybridIndex.build(chunks, embedder, previous=first)
    assert (stats.embedded, stats.reused) == (0, len(chunks))
    assert np.array_equal(again.vectors, first.vectors)

    edited = list(chunks)
    edited[3] = dataclasses.replace(chunks[3], text="entirely new wording", content_hash="changed-hash")
    _, stats = HybridIndex.build(edited, embedder, previous=first)
    assert stats.embedded == 1


def test_vectors_are_not_reused_across_embedders(chunks):
    first, _ = HybridIndex.build(chunks, CountingEmbedder())
    other = CountingEmbedder()
    other.name = "different-model"
    _, stats = HybridIndex.build(chunks, other, previous=first)
    assert stats.reused == 0


def test_save_and_load_round_trip(index, tmp_path):
    index.save(tmp_path)
    assert HybridIndex.exists(tmp_path)
    loaded = HybridIndex.load(tmp_path)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert np.allclose(loaded.vectors, index.vectors)
    assert loaded.meta.embedder == index.meta.embedder
    assert loaded.search_bm25("password length", 3) == index.search_bm25("password length", 3)


def test_loading_a_missing_index_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="rag ingest"):
        HybridIndex.load(tmp_path)


def test_empty_corpus_is_rejected(embedder):
    with pytest.raises(ValueError):
        HybridIndex.build([], embedder)


def test_pipeline_refuses_an_index_built_with_a_different_embedder(index, tmp_path):
    index.save(tmp_path)
    mismatched = Settings(
        _env_file=None, embedding_provider="hash", embedding_model="256", reranker_provider="none", index_dir=tmp_path
    )
    with pytest.raises(ConfigError, match="rag ingest --full"):
        load_pipeline(mismatched, with_llm=False)
