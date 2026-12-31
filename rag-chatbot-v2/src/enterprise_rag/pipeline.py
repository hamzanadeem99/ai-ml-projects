"""The RAG pipeline.

    question ─▶ (rewrite with history) ─▶ hybrid retrieval ─▶ rerank ─▶ confidence gate
            ─▶ grounded generation (JSON) ─▶ citation verification ─▶ answer | "I don't know"

There are three independent reasons to abstain, so a wrong answer needs all three to fail:

1. ``low_confidence``    the best reranked chunk is below the calibrated threshold (no LLM call).
2. ``model_abstained``   the model itself reports the sources are insufficient.
3. ``no_valid_citation`` the answer cites nothing that was actually retrieved.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from . import tracing
from .config import FALLBACK_MESSAGE, Settings
from .embeddings import Embedder
from .index import HybridIndex
from .llm import LLM, LLMOutputError
from .prompts import (
    ANSWER_SCHEMA,
    PROMPT_VERSION,
    REWRITE_SYSTEM,
    SYSTEM_PROMPT,
    build_user_prompt,
    extract_citation_ids,
    strip_invalid_markers,
)
from .rerank import Reranker
from .retrieval import HybridRetriever
from .schemas import Answer, Citation, Hit, Turn

logger = logging.getLogger(__name__)


class LLMAnswer(BaseModel):
    answerable: bool
    answer: str = ""
    citations: list[str] = Field(default_factory=list)


@dataclass
class SearchResult:
    query: str
    candidates: list[Hit]  # fused candidates before reranking, best first
    ranked: list[Hit]  # what the LLM would see, best first
    confidence: float  # best 0-1 relevance among ``ranked``


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)


def _snippet(text: str, limit: int = 240) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _hit_debug(hit: Hit) -> dict[str, Any]:
    return {
        "chunk": hit.chunk.id,
        "rrf": round(hit.rrf_score, 5),
        "bm25_rank": hit.bm25_rank,
        "dense_rank": hit.dense_rank,
        "rerank_score": None if hit.rerank_score is None else round(hit.rerank_score, 3),
        "confidence": None if hit.confidence is None else round(hit.confidence, 4),
    }


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        index: HybridIndex,
        embedder: Embedder,
        reranker: Reranker,
        llm: LLM | None,
    ):
        self.settings = settings
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.llm = llm
        self.retriever = HybridRetriever(
            index,
            embedder,
            bm25_top_k=settings.bm25_top_k,
            dense_top_k=settings.dense_top_k,
            rrf_k=settings.rrf_k,
            bm25_weight=settings.bm25_weight,
            dense_weight=settings.dense_weight,
        )

    # ---- retrieval only (also used by evaluation and threshold calibration) ----------------
    def _search(self, query: str, groups: Collection[str] = ("all",)) -> SearchResult:
        candidates = self.retriever.retrieve(query, groups, limit=self.settings.rerank_candidates)
        ranked = self.reranker.rerank(query, list(candidates), top_n=self.settings.final_top_k) if candidates else []
        confidence = max((h.confidence or 0.0 for h in ranked), default=0.0)
        return SearchResult(query=query, candidates=candidates, ranked=ranked, confidence=confidence)

    def search(self, query: str, groups: Collection[str] = ("all",)) -> SearchResult:
        with tracing.span("rag.search") as current:
            result = self._search(query, groups)
            current.set_attribute("rag.candidates", len(result.candidates))
            current.set_attribute("rag.confidence", round(result.confidence, 4))
            return result

    # ---- full question answering -------------------------------------------------------------
    def ask(
        self,
        question: str,
        history: Sequence[Turn] | None = None,
        groups: Collection[str] = ("all",),
    ) -> Answer:
        with tracing.span("rag.ask", **{"rag.groups": len(tuple(groups))}) as current:
            answer = self._ask(question, history, groups)
            current.set_attribute("rag.answered", answer.answered)
            current.set_attribute("rag.confidence", round(answer.confidence, 4))
            current.set_attribute("rag.context_chunks", len(answer.contexts))
            if answer.abstain_reason:
                current.set_attribute("rag.abstain_reason", answer.abstain_reason)
            if tracing.include_content():
                current.set_attribute("rag.question", question)
            return answer

    def _ask(
        self,
        question: str,
        history: Sequence[Turn] | None = None,
        groups: Collection[str] = ("all",),
    ) -> Answer:
        if self.llm is None:
            raise RuntimeError("This pipeline was built without an LLM; use search() instead.")
        started = time.perf_counter()
        timings: dict[str, float] = {}
        question = question.strip()

        mark = time.perf_counter()
        query = self._standalone_query(question, history or [])
        timings["rewrite_ms"] = _ms(mark)

        mark = time.perf_counter()
        result = self.search(query, groups)
        timings["retrieve_ms"] = _ms(mark)

        if not result.candidates:
            return self._abstain(question, "no_results", result, started, timings)
        if result.confidence < self.settings.effective_abstain_threshold:
            return self._abstain(question, "low_confidence", result, started, timings)

        contexts = [hit.chunk.index_text() for hit in result.ranked]
        mark = time.perf_counter()
        try:
            raw = self.llm.complete_json(SYSTEM_PROMPT, build_user_prompt(query, result.ranked), ANSWER_SCHEMA)
            parsed = LLMAnswer.model_validate(raw)
        except (LLMOutputError, ValidationError) as exc:
            logger.warning("unusable model output: %s", exc)
            return self._abstain(question, "invalid_llm_output", result, started, timings, contexts)
        timings["generate_ms"] = _ms(mark)

        if not parsed.answerable or not parsed.answer.strip():
            return self._abstain(question, "model_abstained", result, started, timings, contexts)

        sources = {f"S{i}": hit for i, hit in enumerate(result.ranked, start=1)}
        claimed = [*extract_citation_ids(parsed.answer), *(c.strip().upper() for c in parsed.citations)]
        cited = [sid for sid in dict.fromkeys(claimed) if sid in sources]
        if not cited:
            return self._abstain(question, "no_valid_citation", result, started, timings, contexts)

        citations = [
            Citation(
                id=sid,
                chunk_id=sources[sid].chunk.id,
                doc_id=sources[sid].chunk.doc_id,
                title=sources[sid].chunk.title,
                section=sources[sid].chunk.section,
                page=sources[sid].chunk.page,
                snippet=_snippet(sources[sid].chunk.text),
                score=sources[sid].confidence,
            )
            for sid in cited
        ]
        answer = Answer(
            question=question,
            answer=strip_invalid_markers(parsed.answer, sources.keys()),
            answered=True,
            citations=citations,
            contexts=contexts,
            candidate_doc_ids=[h.chunk.doc_id for h in result.candidates],
            context_doc_ids=[h.chunk.doc_id for h in result.ranked],
            confidence=result.confidence,
        )
        return self._finish(answer, result, started, timings)

    # ---- helpers -----------------------------------------------------------------------------
    def _standalone_query(self, question: str, history: Sequence[Turn]) -> str:
        recent = list(history)[-self.settings.max_history_turns :]
        if not recent or self.llm is None:
            return question
        transcript = "\n".join(f"{t.role.capitalize()}: {t.content.strip()[:600]}" for t in recent)
        try:
            rewritten = self.llm.complete_text(
                REWRITE_SYSTEM, f"Conversation:\n{transcript}\n\nLatest question: {question}", max_tokens=120
            )
        except Exception:  # rewriting is an optimisation; never fail the request because of it
            logger.exception("query rewrite failed; using the original question")
            return question
        lines = [line.strip().strip("\"'") for line in rewritten.splitlines() if line.strip()]
        return (lines[0][:400] if lines else "") or question

    def _abstain(
        self,
        question: str,
        reason: str,
        result: SearchResult,
        started: float,
        timings: dict[str, float],
        contexts: list[str] | None = None,
    ) -> Answer:
        answer = Answer(
            question=question,
            answer=FALLBACK_MESSAGE,
            answered=False,
            abstain_reason=reason,
            contexts=contexts or [],
            candidate_doc_ids=[h.chunk.doc_id for h in result.candidates],
            context_doc_ids=[h.chunk.doc_id for h in result.ranked],
            confidence=result.confidence,
        )
        return self._finish(answer, result, started, timings)

    def _finish(self, answer: Answer, result: SearchResult, started: float, timings: dict[str, float]) -> Answer:
        timings["total_ms"] = _ms(started)
        answer.debug = {
            "query": result.query,
            "threshold": self.settings.effective_abstain_threshold,
            "prompt_version": PROMPT_VERSION,
            "timings": timings,
            "hits": [_hit_debug(h) for h in result.ranked],
        }
        fields: dict[str, Any] = {
            "answered": answer.answered,
            "abstain_reason": answer.abstain_reason,
            "confidence": round(answer.confidence, 4),
            "docs": sorted(set(answer.context_doc_ids)),
            "latency_ms": timings["total_ms"],
            "timings": dict(timings),
            "prompt_version": PROMPT_VERSION,
        }
        if self.settings.log_questions:
            fields["question"] = answer.question
        else:
            fields["question_chars"] = len(answer.question)
        logger.info("rag.request", extra={"fields": fields})
        return answer
