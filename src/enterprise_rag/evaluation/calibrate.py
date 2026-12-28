"""Calibrate the "I don't know" threshold.

The confidence gate refuses to call the LLM when the best reranked chunk scores below a
threshold. The right value depends on the reranker and the corpus, so it is measured: score the
golden set, then choose the lowest threshold that still rejects most unanswerable questions
while keeping most answerable ones.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from pathlib import Path

from ..bootstrap import load_pipeline
from ..config import Settings
from .dataset import load_golden


def choose_threshold(
    positives: Sequence[float],
    negatives: Sequence[float],
    min_negative_rejection: float = 0.9,
    min_positive_acceptance: float = 0.9,
) -> tuple[float, dict[str, float | bool]]:
    """Pick a threshold from confidence scores of answerable (positives) and unanswerable
    (negatives) questions. A question is accepted when its score is >= the threshold.

    Preference order: (1) the lowest threshold meeting both targets; otherwise (2) the one with
    the best balanced accuracy, flagged ``overlap=True`` because the score distributions overlap.
    """
    if not positives or not negatives:
        raise ValueError("calibration needs both answerable and unanswerable questions")
    values = sorted({*positives, *negatives})
    candidates = [values[0] - 1e-6]
    candidates += [(a + b) / 2 for a, b in zip(values, values[1:], strict=False)]
    candidates.append(values[-1] + 1e-6)

    def rates(t: float) -> tuple[float, float]:
        accept = sum(p >= t for p in positives) / len(positives)
        reject = sum(n < t for n in negatives) / len(negatives)
        return accept, reject

    meeting = [
        t for t in candidates if rates(t)[0] >= min_positive_acceptance and rates(t)[1] >= min_negative_rejection
    ]
    if meeting:
        chosen, overlap = meeting[0], False
    else:
        chosen, overlap = max(candidates, key=lambda t: sum(rates(t)) / 2), True
    accept, reject = rates(chosen)
    return chosen, {"answerable_accepted": accept, "unanswerable_rejected": reject, "overlap": overlap}


def _describe(name: str, scores: Sequence[float]) -> str:
    return (
        f"  {name:<12} n={len(scores):<3} min={min(scores):.3f}  "
        f"median={statistics.median(scores):.3f}  max={max(scores):.3f}"
    )


def run_calibration(settings: Settings, golden_path: Path | None = None) -> str:
    golden = load_golden(golden_path or settings.golden_path)
    pipeline = load_pipeline(settings, with_llm=False)
    positives: list[float] = []
    negatives: list[float] = []
    for item in golden:
        confidence = pipeline.search(item.question, item.groups).confidence
        (positives if item.answerable else negatives).append(confidence)

    threshold, stats = choose_threshold(positives, negatives)
    lines = [
        f"Reranker: {pipeline.reranker.name}   current threshold: {settings.effective_abstain_threshold}",
        "Best-chunk confidence by question type",
        _describe("answerable", positives),
        _describe("unanswerable", negatives),
        "",
        f"Suggested ABSTAIN_THRESHOLD={threshold:.4f}",
        f"  keeps {stats['answerable_accepted']:.0%} of answerable questions, "
        f"rejects {stats['unanswerable_rejected']:.0%} of unanswerable ones before any LLM call",
    ]
    if stats["overlap"]:
        lines.append(
            "  The two groups overlap, so no threshold separates them cleanly. Keep the threshold "
            "conservative and rely on the model's own abstention for the rest."
        )
    lines.append("Add the value to .env, then re-run `rag eval`. With few questions, treat it as a starting point.")
    return "\n".join(lines)
