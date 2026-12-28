"""Deterministic metrics that need no LLM judge.

Ragas covers answer quality (faithfulness, relevancy, context precision/recall). These cover
what Ragas does not: did retrieval surface the right *documents*, did the system refuse exactly
when it should, and does it cite the right sources.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

from .dataset import GoldenItem


def dedupe(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def doc_recall(retrieved: Sequence[str], expected: Collection[str]) -> float:
    """Fraction of the expected documents present in ``retrieved``."""
    wanted = set(expected)
    if not wanted:
        raise ValueError("expected documents must not be empty")
    return len(wanted & set(retrieved)) / len(wanted)


def reciprocal_rank(retrieved: Sequence[str], expected: Collection[str]) -> float:
    wanted = set(expected)
    for rank, doc in enumerate(dedupe(retrieved), start=1):
        if doc in wanted:
            return 1.0 / rank
    return 0.0


def citation_precision(cited: Sequence[str], expected: Collection[str]) -> float | None:
    unique = dedupe(cited)
    if not unique:
        return None
    return len(set(unique) & set(expected)) / len(unique)


@dataclass
class Outcome:
    item: GoldenItem
    answered: bool
    candidate_docs: list[str]  # fused candidates before reranking
    context_docs: list[str]  # documents of the chunks given to the LLM
    cited_docs: list[str]


def summarize(outcomes: Sequence[Outcome]) -> dict[str, float | None]:
    answerable = [o for o in outcomes if o.item.answerable]
    unanswerable = [o for o in outcomes if not o.item.answerable]
    answered = [o for o in answerable if o.answered]

    restricted = [o for o in unanswerable if o.item.source_docs]  # answer exists, but not for this asker
    answer_rate = mean(float(o.answered) for o in answerable)
    return {
        "candidate_doc_recall": mean(doc_recall(o.candidate_docs, o.item.source_docs) for o in answerable),
        "context_doc_hit": mean(float(doc_recall(o.context_docs, o.item.source_docs) > 0) for o in answerable),
        "context_doc_recall": mean(doc_recall(o.context_docs, o.item.source_docs) for o in answerable),
        "mrr": mean(reciprocal_rank(o.context_docs, o.item.source_docs) for o in answerable),
        "answer_rate": answer_rate,
        "false_refusal_rate": None if answer_rate is None else 1.0 - answer_rate,
        "refusal_accuracy": mean(float(not o.answered) for o in unanswerable),
        "citation_hit_rate": mean(float(bool(set(o.cited_docs) & set(o.item.source_docs))) for o in answered),
        "citation_precision": mean(citation_precision(o.cited_docs, o.item.source_docs) for o in answered),
        "acl_leak_rate": mean(
            float(bool((set(o.candidate_docs) | set(o.context_docs)) & set(o.item.source_docs))) for o in restricted
        ),
    }
