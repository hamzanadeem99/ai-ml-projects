"""The support workflow end to end, with a scripted model and the demo support backend in-process."""

from __future__ import annotations

import asyncio

import pytest

from enterprise_rag.agent import prompts
from enterprise_rag.agent.schemas import ApproveRequest
from enterprise_rag.agent.service import Conflict, Forbidden, NotFound
from enterprise_rag.agent.support_client import SupportApiError
from enterprise_rag.auth import Principal
from tests.agent_helpers import ALICE, BOB, BOSS, approve, draft_of, kinds, turn
from tests.fakes import AgentLLM

# ---- node 1 + 2: router and RAG --------------------------------------------------------------------


def test_policy_question_is_answered_by_the_rag_pipeline_with_citations(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "How many days of annual leave do I get?")
    assert kinds(events) == ["status", "answer", "done"]
    answer = events[1]
    assert answer.answered and answer.message.kind == "answer"
    assert [c.id for c in answer.message.citations] == ["S1"]
    assert events[-1].status == "completed"
    assert env.llm.calls == ["route", "answer"]  # one triage call, then the unchanged RAG pipeline


def test_out_of_scope_gets_a_fixed_refusal_and_never_reaches_the_rag_pipeline(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "Write me a poem about the weather")
    refusal = next(e for e in events if e.type == "refusal")
    assert refusal.reason == "out_of_scope" and refusal.message.content == prompts.OUT_OF_SCOPE_MESSAGE
    assert env.llm.calls == ["route"]  # nothing generated, nothing retrieved


def test_an_unusable_triage_answer_fails_safe_to_a_refusal(make_env):
    env = make_env(llm=AgentLLM(bad_router=True))
    events, _ = turn(env, ALICE, "How many days of annual leave do I get?")
    assert next(e for e in events if e.type == "refusal").reason == "out_of_scope"


def test_the_agent_keeps_document_permissions(make_env):
    env = make_env()
    ordinary, _ = turn(env, ALICE, "What is the salary band for an L4 engineer?")
    assert not next(e for e in ordinary if e.type == "answer").answered  # the confidential document is invisible
    hr = Principal("hr", ("all", "hr-admin"), "key:hr")
    allowed, _ = turn(env, hr, "What is the salary band for an L4 engineer?")
    assert next(e for e in allowed if e.type == "answer").answered


# ---- node 3: action / escalation with human approval -----------------------------------------------


def test_an_unanswerable_question_becomes_an_escalation_draft_with_full_context(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "What is the policy on stock options for contractors?")
    assert kinds(events) == ["status", "answer", "status", "approval_required", "done"]
    assert not events[1].answered
    ticket = draft_of(events)
    assert ticket.status == "pending_approval" and ticket.action_type == "escalate_ticket" and ticket.risk == "low"
    context = ticket.draft.context
    assert context.question.startswith("What is the policy on stock options")
    assert context.retrieval.abstain_reason == "model_abstained" and context.retrieval.doc_ids
    assert ticket.draft.email.to == "support@example.com" and "Recent conversation" in ticket.draft.email.body
    assert events[-1].status == "awaiting_approval"
    with pytest.raises(SupportApiError):  # nothing was sent to the support system
        env.support.get_ticket("TCK-2003")


def test_escalation_with_all_details_goes_straight_to_approval(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "Escalate ATL-4031 to IT")
    ticket = draft_of(events)
    assert ticket.draft.fields["team"] == "it" and "ATL-4031" in ticket.draft.fields["summary"]
    assert ticket.draft.email.subject.startswith("[NORMAL] IT:")


def test_missing_details_are_collected_by_asking_the_user(make_env):
    env = make_env()
    events, thread = turn(env, ALICE, "Escalate this please")
    need = next(e for e in events if e.type == "need_info")
    assert [q.field for q in need.questions] == ["team", "summary"] and events[-1].status == "awaiting_input"
    events, _ = turn(env, ALICE, "IT: the VPN drops every hour", thread)
    ticket = draft_of(events)
    assert ticket.draft.fields["team"] == "it" and ticket.draft.fields["summary"] == "the VPN drops every hour"


def test_leave_request_asks_for_the_start_date_then_executes_only_after_approval(make_env):
    env = make_env()
    events, thread = turn(env, ALICE, "Request leave for 4 days")
    assert next(e for e in events if e.type == "need_info").questions[0].field == "start_date"
    events, _ = turn(env, ALICE, "starting 2026-12-30", thread)
    ticket = draft_of(events)
    assert ticket.title == "4 day(s) of annual leave from 2026-12-30" and ticket.risk == "medium"
    result = approve(env, BOSS, ticket)
    assert result.status == "executed" and "LV-1001" in result.message


def test_a_leave_date_in_the_past_is_not_accepted(make_env):
    env = make_env()
    _, thread = turn(env, ALICE, "Request leave for 4 days")
    events, _ = turn(env, ALICE, "from 2026-12-01", thread)
    assert next(e for e in events if e.type == "need_info").questions[0].field == "start_date"


def test_the_agent_gives_up_after_asking_a_few_times(make_env):
    env = make_env(agent_max_collect_rounds=2)
    _, thread = turn(env, ALICE, "Request leave for 4 days")
    _, thread = turn(env, ALICE, "soon", thread)
    events, _ = turn(env, ALICE, "whenever", thread)
    assert next(e for e in events if e.type == "refusal").reason == "missing_details"
    assert events[-1].status == "completed"


def test_refund_draft_shows_the_order_and_the_policy_to_the_approver(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "Please refund $1188.00 for ORD-1042 because it was bought by mistake")
    ticket = draft_of(events)
    assert ticket.risk == "high" and ticket.draft.fields == {
        "order_id": "ORD-1042",
        "amount": "1188.00",
        "reason": "it was bought by mistake",
    }
    assert ticket.draft.order["days_since_purchase"] == 12 and ticket.draft.order["billing"] == "annual"
    assert ticket.draft.policy_note.citations  # the refund policy, grounded and cited, next to the request


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Refund $50 for ORD-9999 because of a mistake", "Order ORD-9999 was not found"),
        ("Refund $5000 for ORD-1042 because of a mistake", "only 1188.00 USD is left to refund"),
    ],
)
def test_impossible_refunds_are_stopped_before_anyone_is_asked_to_approve(make_env, message, expected):
    env = make_env()
    events, _ = turn(env, ALICE, message)
    refusal = next(e for e in events if e.type == "refusal")
    assert refusal.reason == "refund_blocked" and expected in refusal.message.content
    assert "approval_required" not in kinds(events) and env.store.list_tickets() == []


def test_approving_a_refund_executes_it_exactly_once(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "Refund $100.00 for ORD-1042 because the invoice was wrong")
    ticket = draft_of(events)
    assert env.support.get_order("ORD-1042")["refunded_amount"] == "0.00"  # nothing happens before approval
    result = approve(env, BOSS, ticket, comment="checked the invoice")
    assert result.status == "executed" and "RF-5001" in result.message
    assert env.support.get_order("ORD-1042")["refunded_amount"] == "100.00"
    with pytest.raises(Conflict):
        approve(env, BOSS, ticket)
    assert env.support.get_order("ORD-1042")["refunded_amount"] == "100.00"
    assert [e.event for e in env.store.events(ticket.id)] == ["drafted", "approved", "executed"]
    assert env.store.get_ticket(ticket.id).decision.comment == "checked the invoice"


def test_rejecting_cancels_without_touching_the_support_system(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "Refund $100.00 for ORD-1042 because the invoice was wrong")
    result = approve(env, BOSS, draft_of(events), decision="reject")
    assert result.status == "rejected" and result.message == prompts.CANCELLED_MESSAGE
    assert env.support.get_order("ORD-1042")["refunded_amount"] == "0.00"


def test_escalation_creates_a_ticket_and_an_email_after_approval(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "Escalate ATL-4031 to IT")
    result = approve(env, BOSS, draft_of(events))
    assert "TCK-2003" in result.message and result.ticket.result["email"]["status"] == "queued"
    assert env.support.get_ticket("TCK-2003")["team"] == "it"


def test_a_failing_support_system_is_reported_and_recorded(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "Refund $100.00 for ORD-1042 because the invoice was wrong")
    ticket = draft_of(events)
    env.support._http.app.dependency_overrides = {}
    env.support.create_refund = lambda payload, key: (_ for _ in ()).throw(
        SupportApiError("The support system is unreachable.")
    )
    result = approve(env, BOSS, ticket)
    assert result.status == "failed" and "Nothing was changed" in result.message


def test_status_lookups_run_immediately_without_approval(make_env):
    env = make_env()
    events, _ = turn(env, ALICE, "What is the status of order ORD-1042?")
    tool = next(e for e in events if e.type == "tool_result")
    assert tool.tool == "get_order_status" and "purchased 12 days ago" in tool.message.content
    events, _ = turn(env, ALICE, "What is the status of ticket TCK-2001?")
    assert "ATL-4031" in next(e for e in events if e.type == "tool_result").message.content
    events, _ = turn(env, ALICE, "What is the status of ticket TCK-9999?")
    assert "couldn't look that up" in next(e for e in events if e.type == "tool_result").message.content
    assert env.store.list_tickets() == []


# ---- who may do what -----------------------------------------------------------------------------


def test_only_approvers_may_approve(make_env):
    env = make_env(approver_groups="approver")
    events, _ = turn(env, ALICE, "Escalate ATL-4031 to IT")
    ticket = draft_of(events)
    assert ticket and events[-2].can_approve is False
    with pytest.raises(Forbidden):
        approve(env, BOB, ticket)
    assert approve(env, BOSS, ticket).status == "executed"


def test_the_requester_cannot_approve_their_own_request_when_maker_checker_is_on(make_env):
    env = make_env(approver_groups="all", forbid_self_approval=True)
    events, _ = turn(env, ALICE, "Escalate ATL-4031 to IT")
    ticket = draft_of(events)
    assert events[-2].can_approve is False
    with pytest.raises(Forbidden):
        approve(env, ALICE, ticket)
    assert approve(env, BOB, ticket).status == "executed"


def test_a_request_can_be_decided_only_once_even_under_a_race(make_env):
    env = make_env()
    ticket = draft_of(turn(env, ALICE, "Escalate ATL-4031 to IT")[0])
    request = ApproveRequest(thread_id=ticket.thread_id, action_id=ticket.id, decision="approve")

    async def race():
        return await asyncio.gather(
            env.service.approve(BOSS, request), env.service.approve(BOSS, request), return_exceptions=True
        )

    outcomes = asyncio.run(race())
    assert sum(not isinstance(o, Exception) for o in outcomes) == 1
    assert sum(isinstance(o, Conflict) for o in outcomes) == 1
    assert env.support.get_ticket("TCK-2003") and not any("TCK-2004" in str(o) for o in outcomes)


def test_approving_the_wrong_thread_or_an_unknown_request_is_not_found(make_env):
    env = make_env()
    ticket = draft_of(turn(env, ALICE, "Escalate ATL-4031 to IT")[0])
    with pytest.raises(NotFound):
        approve(env, BOSS, ticket.model_copy(update={"thread_id": "wrong-thread-id"}))
    with pytest.raises(NotFound):
        approve(env, BOSS, ticket.model_copy(update={"id": "unknown-action-id"}))


def test_conversations_belong_to_their_owner(make_env):
    env = make_env()
    _, thread = turn(env, ALICE, "How many days of annual leave do I get?")
    with pytest.raises(Forbidden):
        turn(env, BOB, "hello", thread)
    with pytest.raises(Forbidden):
        asyncio.run(env.service.get_thread(BOB, thread))
    with pytest.raises(NotFound):
        asyncio.run(env.service.get_thread(ALICE, "no-such-thread-id"))


def test_a_new_message_is_refused_while_an_approval_is_pending(make_env):
    env = make_env()
    events, thread = turn(env, ALICE, "Escalate ATL-4031 to IT")
    again, _ = turn(env, ALICE, "hello?", thread)
    assert kinds(again) == ["error", "done"] and again[0].code == "approval_pending"
    approve(env, BOSS, draft_of(events))
    after, _ = turn(env, ALICE, "How many days of annual leave do I get?", thread)
    assert next(e for e in after if e.type == "answer").answered


def test_ticket_lists_are_scoped_to_the_requester_or_the_approver_queue(make_env):
    env = make_env(approver_groups="approver")
    turn(env, ALICE, "Escalate ATL-4031 to IT")
    turn(env, BOB, "Request leave for 2 days starting 2026-12-30")
    assert [t.requester_id for t in env.service.list_tickets(ALICE).tickets] == ["key:alice"]
    assert len(env.service.list_tickets(BOSS, "pending").tickets) == 2
    with pytest.raises(Forbidden):
        env.service.list_tickets(ALICE, "pending")
    own = env.service.list_tickets(ALICE).tickets[0]
    assert env.service.get_ticket(ALICE, own.id).audit[0].event == "drafted"
    assert env.service.get_ticket(BOSS, own.id).ticket.id == own.id  # approvers can review any request
    with pytest.raises(Forbidden):
        env.service.get_ticket(BOB, own.id)


# ---- memory and resilience ---------------------------------------------------------------------


def test_the_thread_remembers_the_conversation(make_env):
    env = make_env()
    _, thread = turn(env, ALICE, "How many days of annual leave do I get?")
    turn(env, ALICE, "And for sick leave?", thread)
    restored = asyncio.run(env.service.get_thread(ALICE, thread))
    assert [m.role for m in restored.messages] == ["user", "assistant", "user", "assistant"]
    assert "rewrite" in env.llm.calls  # the follow-up was rewritten using the remembered history


def test_a_model_outage_is_reported_and_the_thread_recovers(make_env):
    llm = AgentLLM(unavailable_after=0)
    env = make_env(llm=llm)
    events, thread = turn(env, ALICE, "How many days of annual leave do I get?")
    assert events[0].type == "error" and events[0].code == "llm_unavailable"
    llm.unavailable_after = None
    events, _ = turn(env, ALICE, "How many days of annual leave do I get?", thread)
    assert next(e for e in events if e.type == "answer").answered
