"""The nodes of the support workflow.

    router ──policy_question──▶ rag ──answered──▶ END
       │                          └─abstained──▶ action_draft (offer to escalate)
       ├─needs_ticket_escalation─▶ action_collect ⇄ action_ask (human supplies missing details)
       │                               ├─read-only─▶ action_lookup ─▶ END
       │                               └─write─────▶ action_draft ─▶ action_approval (human) ─▶ action_execute
       └─out_of_scope───────────▶ fallback ─▶ END                                           └▶ action_cancel

Design rules that keep it safe:
* A node does at most one risky thing. Nodes that wait for a human (``action_ask``, ``action_approval``)
  only call ``interrupt`` and return, because LangGraph re-runs a node from its start when it resumes.
* The model proposes, code validates, a human approves, and only then does ``action_execute`` call a
  write tool, with an idempotency key so a retry can never act twice.
* Refusals and results are rendered from templates and API data, never generated, so they cannot hallucinate.
"""

from __future__ import annotations

import operator
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.types import interrupt
from pydantic import ValidationError

from ..config import Settings
from ..llm import LLM, LLMOutputError
from ..pipeline import RAGPipeline
from ..schemas import Turn
from ..tracing import traced_node
from . import prompts
from .actions import ACTIONS, ActionSpec, extraction_schema, normalise, question_for, title_for, validate
from .models import (
    CitationRef,
    DraftContext,
    EmailDraft,
    MessageRef,
    PolicyNote,
    RetrievalContext,
    RouteDecision,
    TicketDraft,
)
from .schemas import AnswerEvent, MessageOut, RefusalEvent, StatusEvent, ToolResultEvent
from .store import AuditStore
from .support_client import SupportApiError


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict[str, Any]], operator.add]
    principal: dict[str, Any]
    route: str | None
    action_type: str | None
    collected: dict[str, str]
    missing: list[str]
    rounds: int
    answer: dict[str, Any] | None
    draft: dict[str, Any] | None
    decision: dict[str, Any] | None
    result: dict[str, Any] | None
    events: list[dict[str, Any]]


@dataclass
class AgentDeps:
    settings: Settings
    pipeline: RAGPipeline
    llm: LLM  # extraction
    router_llm: LLM  # classification (may be a cheaper model)
    tools: dict[str, StructuredTool]
    store: AuditStore
    now: Callable[[], datetime] = lambda: datetime.now(UTC)  # noqa: E731
    new_id: Callable[[], str] = lambda: uuid.uuid4().hex[:16]  # noqa: E731


# ---- small helpers -----------------------------------------------------------------------------


def _thread_id(config: RunnableConfig) -> str:
    return str(config["configurable"]["thread_id"])


def _message(
    deps: AgentDeps, content: str, kind: str = "text", citations: list[CitationRef] | None = None
) -> dict[str, Any]:
    return {
        "id": deps.new_id(),
        "role": "assistant",
        "content": content,
        "kind": kind,
        "citations": [c.model_dump() for c in citations or []],
        "created_at": deps.now().isoformat(timespec="seconds"),
    }


def _out(message: dict[str, Any]) -> MessageOut:
    return MessageOut.model_validate(message)


def _status(node: str, text: str) -> dict[str, Any]:
    return StatusEvent(node=node, message=text).model_dump(mode="json")


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")


def _render(messages: list[dict[str, Any]]) -> str:
    return "\n".join(f"{m['role']}: {str(m['content'])[:500]}" for m in messages)


def _turns(messages: list[dict[str, Any]], limit: int) -> list[Turn]:
    return [Turn(m["role"], str(m["content"])) for m in messages[-limit:]] if limit else []


def _citation_refs(answer: Any) -> list[CitationRef]:
    return [
        CitationRef(id=c.id, doc_id=c.doc_id, title=c.title, section=c.section, page=c.page, snippet=c.snippet)
        for c in answer.citations
    ]


# ---- node 1: router ----------------------------------------------------------------------------


def classify(llm: LLM, text: str, context: str) -> RouteDecision:
    """Classify with one retry. Anything unusable becomes out_of_scope, the safe default."""
    prompt = (f"Earlier messages:\n{context}\n\n" if context else "") + f"Latest user message:\n{text}"
    for _ in range(2):
        try:
            raw = llm.complete_json(prompts.ROUTER_SYSTEM, prompt, prompts.ROUTER_SCHEMA, max_tokens=250)
            if raw.get("action_type") == "none":
                raw = {**raw, "action_type": None}
            decision = RouteDecision.model_validate(raw)
        except (LLMOutputError, ValidationError):
            continue
        if decision.route == "needs_ticket_escalation" and decision.action_type is None:
            decision = decision.model_copy(update={"action_type": "escalate_ticket"})
        if decision.route != "needs_ticket_escalation":
            decision = decision.model_copy(update={"action_type": None})
        return decision
    return RouteDecision(route="out_of_scope", reason="unclassified")


def make_router(deps: AgentDeps):
    @traced_node("router")
    def router(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        messages = state["messages"]
        decision = classify(
            deps.router_llm,
            _last_user_text(messages),
            _render(messages[:-1][-deps.settings.agent_history_messages :]),
        )
        return {
            "route": decision.route,
            "action_type": decision.action_type,
            # every turn starts clean, so nothing leaks from the previous request
            "collected": {},
            "missing": [],
            "rounds": 0,
            "answer": None,
            "draft": None,
            "decision": None,
            "result": None,
            "events": [_status("router", f"Understood this as {prompts.ROUTE_LABELS[decision.route]}.")],
        }

    return router


def route_after_router(state: AgentState) -> str:
    return {"policy_question": "rag", "needs_ticket_escalation": "action_collect"}.get(state["route"] or "", "fallback")


# ---- node 2: RAG (the exact enterprise-rag pipeline) -------------------------------------------


def make_rag(deps: AgentDeps):
    @traced_node("rag")
    def rag(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        messages, principal = state["messages"], state["principal"]
        question = _last_user_text(messages)
        history = _turns(messages[:-1], deps.settings.agent_history_messages)
        answer = deps.pipeline.ask(question, history, groups=principal["groups"])
        citations = _citation_refs(answer)
        retrieval = RetrievalContext(
            answered=answer.answered,
            abstain_reason=answer.abstain_reason,
            confidence=answer.confidence,
            doc_ids=list(dict.fromkeys(answer.candidate_doc_ids))[:8],
        )
        if answer.answered:
            message = _message(deps, answer.answer, "answer", citations)
            event = AnswerEvent(message=_out(message), answered=True, confidence=answer.confidence)
            return {"answer": retrieval.model_dump(), "messages": [message], "events": [event.model_dump(mode="json")]}

        # Abstained: say so plainly, then offer a human hand-off (nothing is sent without approval).
        message = _message(deps, answer.answer + prompts.ESCALATION_OFFER, "refusal")
        event = AnswerEvent(
            message=_out(message), answered=False, abstain_reason=answer.abstain_reason, confidence=answer.confidence
        )
        return {
            "answer": retrieval.model_dump(),
            "action_type": "escalate_ticket",
            "collected": {"team": "support", "summary": f"Unanswered question: {question[:300]}", "priority": "normal"},
            "messages": [message],
            "events": [event.model_dump(mode="json")],
        }

    return rag


def route_after_rag(state: AgentState) -> str:
    return "__end__" if (state.get("answer") or {}).get("answered") else "action_draft"


# ---- node 3: action / escalation ---------------------------------------------------------------


def _spec(state: AgentState) -> ActionSpec:
    return ACTIONS[state["action_type"]]  # type: ignore[index]


def make_collect(deps: AgentDeps):
    @traced_node("action_collect")
    def action_collect(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        spec = _spec(state)
        today = deps.now().date()
        try:
            raw = deps.llm.complete_json(
                prompts.EXTRACT_SYSTEM.format(today=today.isoformat()),
                f"Conversation:\n{_render(state['messages'][-6:])}\n\nAlready collected: {state['collected']}",
                extraction_schema(spec),
                max_tokens=400,
            )
        except LLMOutputError:
            raw = {}
        collected = {**state["collected"], **normalise(spec, raw)}
        _, missing = validate(spec, collected, today)
        return {
            "collected": collected,
            "missing": missing,
            "events": [_status("action_collect", f"Preparing: {spec.title.lower()}.")],
        }

    return action_collect


def route_after_collect(deps_settings: Settings):
    def route(state: AgentState) -> str:
        if state["missing"]:
            return "action_ask" if state["rounds"] < deps_settings.agent_max_collect_rounds else "action_give_up"
        return "action_draft" if _spec(state).writes else "action_lookup"

    return route


def make_ask(deps: AgentDeps):
    @traced_node("action_ask")
    def action_ask(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        spec = _spec(state)
        reply = interrupt(
            {
                "kind": "need_info",
                "action_type": spec.type,
                "title": spec.title,
                "questions": [{"field": f, "question": question_for(spec, f)} for f in state["missing"]],
                "collected": state["collected"],
            }
        )
        message = {
            "id": deps.new_id(),
            "role": "user",
            "content": str(reply)[:2000],
            "kind": "text",
            "citations": [],
            "created_at": deps.now().isoformat(timespec="seconds"),
        }
        return {"messages": [message], "rounds": state["rounds"] + 1, "events": []}

    return action_ask


def make_give_up(deps: AgentDeps):
    @traced_node("action_give_up")
    def action_give_up(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        message = _message(deps, prompts.GIVE_UP_MESSAGE, "refusal")
        event = RefusalEvent(message=_out(message), reason="missing_details")
        return {"messages": [message], "events": [event.model_dump(mode="json")]}

    return action_give_up


def _render_order(order: dict[str, Any]) -> str:
    return (
        f"Order {order['id']}: {order['product']} ({order['billing']}), {order['amount']} {order['currency']}, "
        f"status {order['status'].replace('_', ' ')}, purchased {order['days_since_purchase']} days ago, "
        f"{order['refunded_amount']} {order['currency']} refunded so far."
    )


def _render_ticket(ticket: dict[str, Any]) -> str:
    return (
        f"Ticket {ticket['id']}: {ticket['subject']}. Status {ticket['status']}, team {ticket['team'].upper()}, "
        f"priority {ticket['priority']}, assigned to {ticket['assignee']}. Last update: {ticket['last_update']}"
    )


def make_lookup(deps: AgentDeps):
    @traced_node("action_lookup")
    def action_lookup(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        spec = _spec(state)
        model, _ = validate(spec, state["collected"], deps.now().date())
        assert model is not None
        tool_name = "get_order_status" if spec.type == "order_status" else "get_ticket_status"
        try:
            data = deps.tools[tool_name].invoke(model.model_dump())
            text = _render_order(data) if spec.type == "order_status" else _render_ticket(data)
        except SupportApiError as exc:
            data, text = {}, f"I couldn't look that up: {exc}"
        message = _message(deps, text, "tool_result")
        event = ToolResultEvent(tool=tool_name, message=_out(message), data=data)
        return {"messages": [message], "events": [event.model_dump(mode="json")]}

    return action_lookup


def _email_for(
    deps: AgentDeps,
    fields: dict[str, Any],
    question: str,
    retrieval: RetrievalContext | None,
    conversation: list[MessageRef],
    requester: str,
) -> EmailDraft:
    team = str(fields["team"])
    found = (
        "no reliable answer was found in the documents"
        if retrieval and not retrieval.answered
        else "see the conversation"
    )
    detail = (
        f" (reason: {retrieval.abstain_reason}, confidence {retrieval.confidence:.2f})"
        if retrieval and not retrieval.answered
        else ""
    )
    transcript = "\n".join(f"- {m.role}: {m.content[:300]}" for m in conversation)
    body = (
        f"Escalated by {requester} through the support assistant.\n\nSummary\n{fields['summary']}\n\n"
        f"Original request\n{question}\n\nAssistant outcome\n{found}{detail}\n\nRecent conversation\n{transcript}"
    )
    return EmailDraft(
        to=deps.settings.team_emails.get(team, deps.settings.team_emails["support"]),
        subject=f"[{str(fields['priority']).upper()}] {team.upper()}: {str(fields['summary'])[:80]}",
        body=body[:4000],
    )


def make_draft(deps: AgentDeps):
    @traced_node("action_draft")
    def action_draft(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        spec = _spec(state)
        today = deps.now().date()
        model, _ = validate(spec, state["collected"], today)
        assert model is not None
        fields = model.model_dump(mode="json")
        principal, thread_id = state["principal"], _thread_id(config)
        messages = state["messages"]
        question = next((m["content"] for m in reversed(messages) if m["role"] == "user" and m["kind"] == "text"), "")
        conversation = [MessageRef(role=m["role"], content=str(m["content"])[:600]) for m in messages[-6:]]
        retrieval = RetrievalContext.model_validate(state["answer"]) if state.get("answer") else None

        order, policy_note = None, None
        if spec.type == "refund":
            try:
                order = deps.tools["get_order_status"].invoke({"order_id": fields["order_id"]})
            except SupportApiError as exc:
                return _stop(deps, f"I can't prepare that refund: {exc}", "refund_blocked")
            remaining = Decimal(order["amount"]) - Decimal(order["refunded_amount"])
            if Decimal(fields["amount"]) > remaining:
                return _stop(
                    deps,
                    f"I can't prepare that refund: only {remaining:.2f} {order['currency']} is left to refund "
                    f"on {order['id']}.",
                    "refund_blocked",
                )
            policy = deps.pipeline.ask(
                f"What is the refund policy for {order['billing']} {order['product']} plans, "
                "including any time limits?",
                groups=principal["groups"],
            )
            if policy.answered:
                policy_note = PolicyNote(text=policy.answer, citations=_citation_refs(policy))

        draft = TicketDraft(
            action_id=deps.new_id(),
            thread_id=thread_id,
            action_type=spec.type,
            title=title_for(spec, fields),
            summary=str(fields.get("summary") or title_for(spec, fields)),
            fields=fields,
            risk=spec.risk,
            email=_email_for(deps, fields, question, retrieval, conversation, principal["id"])
            if spec.type == "escalate_ticket"
            else None,
            policy_note=policy_note,
            order=order,
            context=DraftContext(question=question, conversation=conversation, retrieval=retrieval),
            created_at=deps.now(),
        )
        deps.store.create_ticket(draft, requester_id=principal["id"])
        return {
            "draft": draft.model_dump(mode="json"),
            "events": [_status("action_draft", "Drafted the request for approval.")],
        }

    return action_draft


def _stop(deps: AgentDeps, text: str, reason: str) -> dict[str, Any]:
    message = _message(deps, text, "refusal")
    return {
        "draft": None,
        "messages": [message],
        "events": [RefusalEvent(message=_out(message), reason=reason).model_dump(mode="json")],
    }


def route_after_draft(state: AgentState) -> str:
    return "action_approval" if state.get("draft") else "__end__"


def make_approval(deps: AgentDeps):
    @traced_node("action_approval")
    def action_approval(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        decision = interrupt({"kind": "approval_required", "action_id": state["draft"]["action_id"]})  # type: ignore[index]
        return {"decision": decision, "events": []}

    return action_approval


def route_after_approval(state: AgentState) -> str:
    return "action_execute" if (state.get("decision") or {}).get("decision") == "approve" else "action_cancel"


def make_execute(deps: AgentDeps):
    @traced_node("action_execute")
    def action_execute(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        draft = TicketDraft.model_validate(state["draft"])
        key = f"{draft.thread_id}:{draft.action_id}"
        fields, tools, requester = draft.fields, deps.tools, state["principal"]["id"]
        try:
            if draft.action_type == "escalate_ticket":
                ticket = tools["create_ticket"].invoke(
                    {
                        "team": fields["team"],
                        "summary": fields["summary"],
                        "priority": fields["priority"],
                        "requester_id": requester,
                        "related_ticket_id": fields.get("related_ticket_id"),
                        "context": draft.context.model_dump(mode="json"),
                        "idempotency_key": f"{key}:ticket",
                    }
                )
                assert draft.email is not None
                mail = tools["send_email"].invoke({**draft.email.model_dump(), "idempotency_key": f"{key}:email"})
                result = {"ticket": ticket, "email": mail}
                team = str(fields["team"]).upper()
                text = f"Done. Ticket {ticket['ticket_id']} was created for the {team} team and an email was queued."
            elif draft.action_type == "refund":
                refund = tools["issue_refund"].invoke(
                    {
                        "order_id": fields["order_id"],
                        "amount": str(fields["amount"]),
                        "reason": fields["reason"],
                        "requested_by": requester,
                        "idempotency_key": key,
                    }
                )
                result = {"refund": refund}
                text = (
                    f"Done. Refund {refund['refund_id']} for {refund['amount']} {refund['currency']} "
                    f"on {refund['order_id']} was processed."
                )
            else:
                leave = tools["submit_leave_request"].invoke(
                    {
                        "employee_id": requester,
                        "leave_type": fields["leave_type"],
                        "start_date": str(fields["start_date"]),
                        "days": fields["days"],
                        "reason": fields.get("reason"),
                        "idempotency_key": key,
                    }
                )
                result = {"leave": leave}
                text = (
                    f"Done. Leave request {leave['request_id']} for {leave['days']} day(s) "
                    f"from {leave['start_date']} was submitted."
                )
            deps.store.finish(draft.action_id, "executed", result, actor="agent")
        except SupportApiError as exc:
            deps.store.finish(draft.action_id, "failed", {"error": str(exc)}, actor="agent")
            text, result = (
                f"The request was approved but the support system rejected it: {exc} Nothing was changed.",
                {"error": str(exc)},
            )
        message = _message(deps, text, "action_result")
        return {"result": result, "messages": [message], "events": []}

    return action_execute


def make_cancel(deps: AgentDeps):
    @traced_node("action_cancel")
    def action_cancel(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        return {"messages": [_message(deps, prompts.CANCELLED_MESSAGE, "action_result")], "events": []}

    return action_cancel


# ---- node 4: fallback / abstain ----------------------------------------------------------------


def make_fallback(deps: AgentDeps):
    @traced_node("fallback")
    def fallback(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        message = _message(deps, prompts.OUT_OF_SCOPE_MESSAGE, "refusal")
        event = RefusalEvent(message=_out(message), reason="out_of_scope")
        return {"messages": [message], "events": [event.model_dump(mode="json")]}

    return fallback
