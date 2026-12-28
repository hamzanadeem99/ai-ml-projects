"""Ragas scoring (Ragas 0.4 "collections" metrics).

Four metrics, each judged by an LLM:

* faithfulness       is every claim in the answer supported by the retrieved context? (generation)
* answer_relevancy   does the answer address the question? (generation)
* context_precision  are the relevant chunks ranked above the irrelevant ones? (retrieval)
* context_recall     does the retrieved context contain everything the reference answer needs?

The judge defaults to the generation provider/model; set ``JUDGE_MODEL`` to use a different one.
Keep the judge fixed between runs, otherwise scores are not comparable.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Any

from ..config import ConfigError, Settings
from ..embeddings import Embedder

logger = logging.getLogger(__name__)

METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


@dataclass
class RagasRow:
    user_input: str
    response: str
    retrieved_contexts: list[str]
    reference: str


def build_judge_llm(settings: Settings, http_client: Any = None) -> Any:
    from ragas.llms import llm_factory

    model = settings.resolved_judge_model
    if settings.llm_provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise ConfigError("The Ragas judge needs ANTHROPIC_API_KEY (or set LLM_PROVIDER=openai)")
        import anthropic

        client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
            http_client=http_client,
        )
        return llm_factory(model, provider="anthropic", client=client, max_tokens=4096)

    if settings.openai_api_key is None or not model:
        raise ConfigError("The Ragas judge needs OPENAI_API_KEY and OPENAI_MODEL (or JUDGE_MODEL)")
    import openai

    client = openai.AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        http_client=http_client,
    )
    return llm_factory(model, provider="openai", client=client, max_tokens=4096)


def build_embeddings_adapter(embedder: Embedder) -> Any:
    """Expose the pipeline's own embedder to Ragas, so no extra embedding API key is needed."""
    from ragas.embeddings.base import BaseRagasEmbedding

    class PipelineEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return embedder.embed_query(text).tolist()

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

    return PipelineEmbeddings()


async def _score_row(row: RagasRow, metrics: dict[str, Any], gate: asyncio.Semaphore) -> dict[str, float | None]:
    calls = {
        "faithfulness": metrics["faithfulness"].ascore(
            user_input=row.user_input, response=row.response, retrieved_contexts=row.retrieved_contexts
        ),
        "answer_relevancy": metrics["answer_relevancy"].ascore(user_input=row.user_input, response=row.response),
        "context_precision": metrics["context_precision"].ascore(
            user_input=row.user_input, reference=row.reference, retrieved_contexts=row.retrieved_contexts
        ),
        "context_recall": metrics["context_recall"].ascore(
            user_input=row.user_input, retrieved_contexts=row.retrieved_contexts, reference=row.reference
        ),
    }
    async with gate:
        results = await asyncio.gather(*calls.values(), return_exceptions=True)
    scores: dict[str, float | None] = {}
    for name, result in zip(calls, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning("ragas %s failed for %r: %s", name, row.user_input[:60], result)
            scores[name] = None
            continue
        value = float(result.value)
        scores[name] = None if math.isnan(value) else value
    return scores


def score_with_ragas(
    rows: list[RagasRow],
    settings: Settings,
    embedder: Embedder,
    *,
    concurrency: int = 4,
    llm: Any = None,
    embeddings: Any = None,
) -> list[dict[str, float | None]]:
    """Score every row. ``llm``/``embeddings`` can be injected (used by the offline tests)."""
    if not rows:
        return []
    try:
        from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    except ImportError as exc:
        raise ConfigError(
            "Ragas is not installed. Run `uv sync` (the eval group is installed by default) or use --no-ragas."
        ) from exc

    judge = llm or build_judge_llm(settings)
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings or build_embeddings_adapter(embedder)),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }

    async def run() -> list[dict[str, float | None]]:
        gate = asyncio.Semaphore(concurrency)
        return list(await asyncio.gather(*(_score_row(row, metrics, gate) for row in rows)))

    return asyncio.run(run())
