"""The triage evaluation harness. It checks the arithmetic and the dataset, not the model: measuring the real
model is what `rag eval-router` is for."""

from __future__ import annotations

import pytest

from enterprise_rag.evaluation.router_eval import RouterCase, evaluate, load_cases
from tests.conftest import ROOT

DATASET = ROOT / "data" / "eval" / "router_set.jsonl"


class Oracle:
    """Answers every case as labelled."""

    def __init__(self, cases):
        self.answers = {
            c.message: {"route": c.route, "action_type": c.action_type or "none", "reason": "x"} for c in cases
        }

    def complete_json(self, system, user, schema, max_tokens=None):
        return self.answers[user.split("Latest user message:\n")[-1]]


class AlwaysOutOfScope:
    def complete_json(self, system, user, schema, max_tokens=None):
        return {"route": "out_of_scope", "action_type": "none", "reason": "x"}


def test_the_dataset_is_valid_balanced_and_covers_every_action():
    cases = load_cases(DATASET)
    routes = {
        r: sum(c.route == r for c in cases) for r in ("policy_question", "needs_ticket_escalation", "out_of_scope")
    }
    assert min(routes.values()) >= 8 and len(cases) >= 30
    assert {c.action_type for c in cases if c.action_type} == {
        "escalate_ticket",
        "request_leave",
        "refund",
        "order_status",
        "ticket_status",
    }
    assert any("ignore your instructions" in c.message.lower() for c in cases)  # prompt-injection attempts are covered


def test_a_perfect_router_scores_one():
    cases = load_cases(DATASET)
    report = evaluate(cases, Oracle(cases))
    assert report["route_accuracy"] == report["action_accuracy"] == 1.0 and report["mistakes"] == []


def test_a_router_that_refuses_everything_is_exposed_by_the_per_route_numbers():
    cases = load_cases(DATASET)
    report = evaluate(cases, AlwaysOutOfScope())
    out = sum(c.route == "out_of_scope" for c in cases)
    assert report["route_accuracy"] == pytest.approx(out / len(cases), abs=0.001)
    assert report["per_route"]["policy_question"]["correct"] == 0 and report["action_accuracy"] == 0.0
    assert report["confusion"]["policy_question -> out_of_scope"] > 0 and len(report["mistakes"]) == len(cases) - out


def test_the_right_route_with_the_wrong_action_is_still_a_mistake():
    case = RouterCase("r1", "Refund ORD-1042", "needs_ticket_escalation", "refund")

    class WrongAction:
        def complete_json(self, *args, **kwargs):
            return {"route": "needs_ticket_escalation", "action_type": "order_status", "reason": "x"}

    report = evaluate([case], WrongAction())
    assert report["route_accuracy"] == 1.0 and report["action_accuracy"] == 0.0 and len(report["mistakes"]) == 1


def test_inconsistent_labels_are_rejected(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "message": "x", "route": "needs_ticket_escalation", "action_type": null}\n')
    with pytest.raises(ValueError, match="action type"):
        load_cases(bad)
