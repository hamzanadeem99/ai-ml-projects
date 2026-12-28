"""Run the golden set end to end and report.

Modes
  full             retrieval + generation + Ragas (needs LLM keys)
  --no-ragas       skips the LLM-judged metrics (still calls the generation LLM)
  --retrieval-only no generation at all; the "answered" decision is the confidence gate alone
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from ..bootstrap import load_pipeline
from ..config import ConfigError, Settings
from ..pipeline import RAGPipeline
from ..prompts import PROMPT_VERSION
from .dataset import GoldenItem, load_golden
from .metrics import Outcome, mean, summarize
from .ragas_eval import METRIC_NAMES, RagasRow, score_with_ragas

RETRIEVAL_METRICS = {"candidate_doc_recall", "context_doc_hit", "context_doc_recall", "mrr", "acl_leak_rate"}


@dataclass
class ItemResult:
    item: GoldenItem
    answer: str
    answered: bool
    abstain_reason: str | None
    confidence: float
    candidate_docs: list[str]
    context_docs: list[str]
    cited_docs: list[str]
    contexts: list[str]
    ragas: dict[str, float | None] = field(default_factory=dict)


@dataclass
class EvalReport:
    mode: str
    created_at: str
    config: dict[str, Any]
    metrics: dict[str, float | None]
    items: list[ItemResult]
    failures: list[str]


def load_thresholds(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {"min": {}, "max": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"min": data.get("min", {}), "max": data.get("max", {})}


def check_thresholds(
    metrics: dict[str, float | None], thresholds: dict[str, dict[str, float]], expected: set[str]
) -> list[str]:
    """Return a human-readable failure for every violated bound. Unmeasured metrics only fail
    when they were expected to be measured in this run."""
    failures: list[str] = []
    for bound, compare in (("min", lambda v, t: v < t), ("max", lambda v, t: v > t)):
        for name, limit in thresholds.get(bound, {}).items():
            value = metrics.get(name)
            if value is None:
                if name in expected:
                    failures.append(f"{name}: not measured (required {bound} {limit})")
            elif compare(value, limit):
                failures.append(f"{name}: {value:.3f} violates {bound} {limit}")
    return failures


def _run_items(
    pipeline: RAGPipeline, settings: Settings, golden: list[GoldenItem], retrieval_only: bool
) -> list[ItemResult]:
    threshold = settings.effective_abstain_threshold
    results: list[ItemResult] = []
    for item in golden:
        if retrieval_only:
            found = pipeline.search(item.question, item.groups)
            answered = bool(found.ranked) and found.confidence >= threshold
            results.append(
                ItemResult(
                    item=item,
                    answer="",
                    answered=answered,
                    abstain_reason=None if answered else "low_confidence",
                    confidence=found.confidence,
                    candidate_docs=[h.chunk.doc_id for h in found.candidates],
                    context_docs=[h.chunk.doc_id for h in found.ranked],
                    cited_docs=[],
                    contexts=[h.chunk.index_text() for h in found.ranked],
                )
            )
        else:
            result = pipeline.ask(item.question, groups=item.groups)
            results.append(
                ItemResult(
                    item=item,
                    answer=result.answer,
                    answered=result.answered,
                    abstain_reason=result.abstain_reason,
                    confidence=result.confidence,
                    candidate_docs=result.candidate_doc_ids,
                    context_docs=result.context_doc_ids,
                    cited_docs=[c.doc_id for c in result.citations],
                    contexts=result.contexts,
                )
            )
    return results


def run_evaluation(
    settings: Settings,
    golden_path: Path | None = None,
    *,
    retrieval_only: bool = False,
    with_ragas: bool = True,
    limit: int | None = None,
    pipeline: RAGPipeline | None = None,
    judge_llm: Any = None,
) -> EvalReport:
    """``pipeline`` and ``judge_llm`` can be injected (notebooks, offline tests)."""
    use_ragas = with_ragas and not retrieval_only
    if use_ragas and find_spec("ragas") is None:  # fail now, before any generation calls are paid for
        raise ConfigError("Ragas is not installed. Run `uv sync` (the eval group is on by default) or use --no-ragas.")
    golden = load_golden(golden_path or settings.golden_path)
    if limit:
        golden = golden[:limit]
    pipeline = pipeline or load_pipeline(settings, with_llm=not retrieval_only)
    results = _run_items(pipeline, settings, golden, retrieval_only)

    metrics = summarize([Outcome(r.item, r.answered, r.candidate_docs, r.context_docs, r.cited_docs) for r in results])

    if retrieval_only:  # nothing was generated, so citation metrics do not exist
        metrics["citation_hit_rate"] = metrics["citation_precision"] = None

    if use_ragas:
        scored = [r for r in results if r.item.answerable and r.answered]
        rows = [RagasRow(r.item.question, r.answer, r.contexts, r.item.reference) for r in scored]
        for r, scores in zip(scored, score_with_ragas(rows, settings, pipeline.embedder, llm=judge_llm), strict=True):
            r.ragas = scores
        for name in METRIC_NAMES:
            metrics[name] = mean(r.ragas.get(name) for r in scored)
        metrics["ragas_samples"] = float(len(scored))

    expected = set(METRIC_NAMES) if use_ragas else set()
    expected |= {name for name, value in metrics.items() if value is not None}
    thresholds = load_thresholds(settings.thresholds_path)
    if retrieval_only:  # the gate-only "answered" flag is informational, so only retrieval is gated
        thresholds = {b: {k: v for k, v in d.items() if k in RETRIEVAL_METRICS} for b, d in thresholds.items()}
    failures = check_thresholds(metrics, thresholds, expected)

    return EvalReport(
        mode="retrieval-only" if retrieval_only else ("full" if use_ragas else "no-ragas"),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        config={
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "judge_model": settings.resolved_judge_model,
            "embedder": pipeline.index.meta.embedder,
            "reranker": pipeline.reranker.name,
            "abstain_threshold": settings.effective_abstain_threshold,
            "final_top_k": settings.final_top_k,
            "rerank_candidates": settings.rerank_candidates,
            "prompt_version": PROMPT_VERSION,
            "n_chunks": pipeline.index.meta.n_chunks,
        },
        metrics=metrics,
        items=results,
        failures=failures,
    )


def save_report(report: EvalReport, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at.replace(":", "").replace("-", "").replace("+0000", "").split("+")[0]
    path = directory / f"eval_{report.mode}_{stamp}.json"
    path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def problem_items(report: EvalReport) -> list[str]:
    """One line per question that went wrong, to guide debugging."""
    lines: list[str] = []
    for r in report.items:
        item = r.item
        if item.answerable and not r.answered:
            why = f"{r.abstain_reason}, confidence {r.confidence:.2f}"
            lines.append(f"{item.id}  false refusal ({why}): {item.question}")
        elif item.answerable and not set(r.context_docs) & set(item.source_docs):
            lines.append(f"{item.id}  right document not retrieved: {item.question}")
        elif not item.answerable and set(r.candidate_docs + r.context_docs) & set(item.source_docs):
            lines.append(f"{item.id}  ACCESS CONTROL LEAK, a restricted document was retrieved: {item.question}")
        elif not item.answerable and r.answered:
            if report.mode == "retrieval-only":
                what = "passed the confidence gate (the model must still refuse)"
            else:
                what = "was answered but should be refused"
            lines.append(f"{item.id}  {what}: {item.question}")
        elif (r.ragas.get("faithfulness") or 1.0) < 0.7:
            lines.append(f"{item.id}  low faithfulness ({r.ragas['faithfulness']:.2f}): {item.question}")
    return lines


def _fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.2f}"


def format_report(report: EvalReport) -> str:
    items = report.items
    n_ans = sum(1 for r in items if r.item.answerable)
    m = report.metrics
    out = [
        f"Evaluation ({report.mode}): {len(items)} questions, {n_ans} answerable, "
        f"{len(items) - n_ans} should be refused",
        f"embedder={report.config['embedder']}  reranker={report.config['reranker']}  "
        f"llm={report.config['llm_model'] or '-'}  abstain_threshold={report.config['abstain_threshold']}",
        "",
        "Retrieval (documents)",
        f"  candidate_doc_recall  {_fmt(m.get('candidate_doc_recall'))}   expected docs among the fused candidates",
        f"  context_doc_hit       {_fmt(m.get('context_doc_hit'))}   expected doc present in the final context",
        f"  context_doc_recall    {_fmt(m.get('context_doc_recall'))}   share of expected docs in the context",
        f"  mrr                   {_fmt(m.get('mrr'))}   rank of the first expected doc",
        "",
        "Behaviour",
        f"  answer_rate           {_fmt(m.get('answer_rate'))}   answerable questions that got an answer",
        f"  false_refusal_rate    {_fmt(m.get('false_refusal_rate'))}",
        f"  refusal_accuracy      {_fmt(m.get('refusal_accuracy'))}   unanswerable questions correctly refused",
        f"  citation_hit_rate     {_fmt(m.get('citation_hit_rate'))}   answers citing an expected document",
        f"  citation_precision    {_fmt(m.get('citation_precision'))}   cited documents that were expected",
        f"  acl_leak_rate         {_fmt(m.get('acl_leak_rate'))}   restricted docs that surfaced for the wrong asker",
    ]
    if report.mode == "full":
        out += ["", f"Ragas (LLM judge, {int(m.get('ragas_samples') or 0)} answered questions)"]
        out += [f"  {name:<20}  {_fmt(m.get(name))}" for name in METRIC_NAMES]
    problems = problem_items(report)
    if problems:
        out += ["", "Questions to look at", *[f"  {line}" for line in problems]]
    out += ["", "Release gate: " + ("PASS" if not report.failures else "FAIL")]
    out += [f"  - {failure}" for failure in report.failures]
    return "\n".join(out)
