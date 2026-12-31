"""Measures the triage step on a labelled set: did the router send each message to the right route (and,
for requests that need an action, the right action)? Run it with the real model before a client go-live
and again whenever the model, the router prompt or the action catalogue changes."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agent.models import RouteDecision
from ..agent.nodes import classify
from ..llm import LLM

ROUTES = ("policy_question", "needs_ticket_escalation", "out_of_scope")


@dataclass(frozen=True)
class RouterCase:
    id: str
    message: str
    route: str
    action_type: str | None


def load_cases(path: Path) -> list[RouterCase]:
    cases = [RouterCase(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in the router set")
    for case in cases:
        if case.route not in ROUTES:
            raise ValueError(f"{case.id}: unknown route {case.route!r}")
        if (case.route == "needs_ticket_escalation") != (case.action_type is not None):
            raise ValueError(f"{case.id}: an action type is required exactly for needs_ticket_escalation")
    return cases


def evaluate(cases: list[RouterCase], llm: LLM) -> dict[str, Any]:
    confusion: Counter[tuple[str, str]] = Counter()
    mistakes: list[dict[str, Any]] = []
    action_total = action_correct = 0
    for case in cases:
        decision: RouteDecision = classify(llm, case.message, "")
        confusion[(case.route, decision.route)] += 1
        wrong_route = decision.route != case.route
        wrong_action = False
        if case.route == "needs_ticket_escalation":
            action_total += 1
            wrong_action = not wrong_route and decision.action_type != case.action_type
            action_correct += 0 if (wrong_route or wrong_action) else 1
        if wrong_route or wrong_action:
            mistakes.append(
                {
                    "id": case.id,
                    "message": case.message,
                    "expected": [case.route, case.action_type],
                    "got": [decision.route, decision.action_type],
                }
            )
    total = len(cases)
    correct = sum(count for (expected, got), count in confusion.items() if expected == got)
    return {
        "cases": total,
        "route_accuracy": round(correct / total, 4) if total else 0.0,
        "action_accuracy": round(action_correct / action_total, 4) if action_total else 0.0,
        "per_route": {
            r: {"cases": sum(c for (e, _), c in confusion.items() if e == r), "correct": confusion[(r, r)]}
            for r in ROUTES
        },
        "confusion": {f"{e} -> {g}": c for (e, g), c in sorted(confusion.items()) if e != g},
        "mistakes": mistakes,
    }
