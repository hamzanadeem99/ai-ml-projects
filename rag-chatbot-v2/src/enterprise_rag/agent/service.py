"""The application service around the graph: turns, approvals, threads and tickets.

It owns the rules that must hold regardless of how the graph is wired:
* a conversation thread belongs to the user who started it;
* only members of an approver group may approve, optionally never their own request (maker-checker);
* a request can be decided exactly once, and only while the graph is really waiting for that decision.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from typing import Any

from langgraph.types import Command
from pydantic import BaseModel, TypeAdapter

from .. import tracing
from ..auth import Principal, is_approver
from ..config import Settings
from ..llm import LLMUnavailable, build_llm
from ..pipeline import RAGPipeline
from .graph import build_graph
from .nodes import AgentDeps
from .schemas import (
    ApprovalEvent,
    ApproveRequest,
    ApproveResponse,
    AuditEventOut,
    DoneEvent,
    ErrorEvent,
    MessageOut,
    NeedInfoEvent,
    StreamEvent,
    ThreadOut,
    TicketDetail,
    TicketList,
    TicketOut,
)
from .store import AuditStore
from .support_client import SupportApiClient
from .tools import build_tools

logger = logging.getLogger(__name__)
_event_adapter: TypeAdapter[Any] = TypeAdapter(StreamEvent)


class AgentError(Exception):
    status = 400


class NotFound(AgentError):
    status = 404


class Forbidden(AgentError):
    status = 403


class Conflict(AgentError):
    status = 409


class AgentService:
    def __init__(self, graph: Any, store: AuditStore, settings: Settings):
        self.graph = graph
        self.store = store
        self.settings = settings

    # ---- helpers -----------------------------------------------------------------------------
    @staticmethod
    def new_thread_id() -> str:
        return uuid.uuid4().hex

    def _config(self, thread_id: str, principal: Principal) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id, **tracing.carrier()},  # carries the W3C trace context
            "metadata": {"principal_id": principal.id},
            "tags": ["support-agent"],
            "run_name": "support-agent",
        }

    async def _pending(self, config: dict[str, Any]) -> dict[str, Any] | None:
        snapshot = await self.graph.aget_state(config)
        for task in snapshot.tasks:
            for interrupt in task.interrupts:
                return interrupt.value
        return None

    def can_approve(self, principal: Principal, ticket: TicketOut) -> bool:
        if not is_approver(principal, self.settings):
            return False
        return not (self.settings.forbid_self_approval and ticket.requester_id == principal.id)

    def check_thread(self, principal: Principal, thread_id: str) -> None:
        owner = self.store.thread_owner(thread_id)
        if owner is not None and owner != principal.id:
            raise Forbidden("This conversation belongs to another user.")

    def _interrupt_event(self, value: dict[str, Any], principal: Principal) -> NeedInfoEvent | ApprovalEvent:
        if value["kind"] == "need_info":
            return NeedInfoEvent(
                action_type=value["action_type"],
                title=value["title"],
                questions=value["questions"],
                collected=value.get("collected", {}),
            )
        ticket = self.store.get_ticket(value["action_id"])
        assert ticket is not None
        return ApprovalEvent(ticket=ticket, can_approve=self.can_approve(principal, ticket))

    # ---- a chat turn -------------------------------------------------------------------------
    async def stream_turn(
        self, principal: Principal, message: str, thread_id: str | None = None
    ) -> AsyncIterator[BaseModel]:
        thread_id = thread_id or self.new_thread_id()
        if not self.store.ensure_thread(thread_id, principal.id):
            raise Forbidden("This conversation belongs to another user.")
        with tracing.span("agent.turn", **{"agent.thread_id": thread_id, "enduser.id": principal.id}) as span:
            if tracing.include_content():
                span.set_attribute("agent.message", message)
            config = self._config(thread_id, principal)
            pending = await self._pending(config)
            if pending and pending["kind"] == "approval_required":
                yield ErrorEvent(
                    code="approval_pending",
                    message="A request is waiting for approval. Approve or reject it before sending a new message.",
                )
                yield DoneEvent(thread_id=thread_id, status="awaiting_approval", trace_id=tracing.current_trace_id())
                return

            if pending:  # the message is the answer to the agent's question
                graph_input: Any = Command(resume=message)
            else:
                graph_input = {
                    "messages": [
                        {
                            "id": uuid.uuid4().hex[:16],
                            "role": "user",
                            "content": message,
                            "kind": "text",
                            "citations": [],
                            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        }
                    ],
                    "principal": {"id": principal.id, "name": principal.name, "groups": list(principal.groups)},
                }

            status = "completed"
            try:
                async for chunk in self.graph.astream(graph_input, config, stream_mode="updates"):
                    for node, update in chunk.items():
                        if node == "__interrupt__":
                            for interrupt in update:
                                event = self._interrupt_event(interrupt.value, principal)
                                status = "awaiting_input" if event.type == "need_info" else "awaiting_approval"
                                yield event
                            continue
                        for raw in (update or {}).get("events", []):
                            yield _event_adapter.validate_python(raw)
            except LLMUnavailable as exc:
                logger.error("language model unavailable: %s", exc)
                yield ErrorEvent(
                    code="llm_unavailable", message="The language model is temporarily unavailable. Please retry."
                )
            yield DoneEvent(thread_id=thread_id, status=status, trace_id=tracing.current_trace_id())

    # ---- human decision ----------------------------------------------------------------------
    async def approve(self, principal: Principal, request: ApproveRequest) -> ApproveResponse:
        ticket = self.store.get_ticket(request.action_id)
        if ticket is None or ticket.thread_id != request.thread_id:
            raise NotFound("That request was not found.")
        if not is_approver(principal, self.settings):
            raise Forbidden("You are not allowed to approve requests.")
        if self.settings.forbid_self_approval and ticket.requester_id == principal.id:
            raise Forbidden("The person who made a request cannot approve it.")
        if ticket.status != "pending_approval":
            raise Conflict(f"This request was already {ticket.status.replace('_', ' ')}.")

        with tracing.span(
            "agent.approval",
            **{
                "agent.thread_id": request.thread_id,
                "agent.decision": request.decision,
                "agent.action_type": ticket.action_type,
                "enduser.id": principal.id,
            },
        ):
            config = self._config(request.thread_id, principal)
            pending = await self._pending(config)
            if not pending or pending.get("action_id") != request.action_id:
                raise Conflict("This request is no longer waiting for approval.")
            if not self.store.claim(ticket.id, principal.id, request.decision, request.comment):
                raise Conflict("Someone else already decided this request.")
            try:
                final = await self.graph.ainvoke(
                    Command(
                        resume={"decision": request.decision, "approver_id": principal.id, "comment": request.comment}
                    ),
                    config,
                )
            except Exception as exc:
                logger.exception("resuming the approved action failed")
                self.store.finish(ticket.id, "failed", {"error": f"{type(exc).__name__}: {exc}"})
                raise
        updated = self.store.get_ticket(ticket.id)
        assert updated is not None
        text = next((m["content"] for m in reversed(final["messages"]) if m["role"] == "assistant"), "")
        return ApproveResponse(status=updated.status, message=text, ticket=updated)

    # ---- reads -------------------------------------------------------------------------------
    async def get_thread(self, principal: Principal, thread_id: str) -> ThreadOut:
        owner = self.store.thread_owner(thread_id)
        if owner is None:
            raise NotFound("That conversation was not found.")
        if owner != principal.id:
            raise Forbidden("This conversation belongs to another user.")
        config = self._config(thread_id, principal)
        snapshot = await self.graph.aget_state(config)
        messages = [MessageOut.model_validate(m) for m in (snapshot.values or {}).get("messages", [])]
        pending = await self._pending(config)
        return ThreadOut(
            thread_id=thread_id,
            messages=messages,
            pending=self._interrupt_event(pending, principal) if pending else None,
        )

    def list_tickets(self, principal: Principal, scope: str = "mine") -> TicketList:
        if scope == "pending":
            if not is_approver(principal, self.settings):
                raise Forbidden("Only approvers can see requests waiting for approval.")
            return TicketList(tickets=self.store.list_tickets(status="pending_approval"))
        return TicketList(tickets=self.store.list_tickets(requester_id=principal.id))

    def get_ticket(self, principal: Principal, ticket_id: str) -> TicketDetail:
        ticket = self.store.get_ticket(ticket_id)
        if ticket is None:
            raise NotFound("That request was not found.")
        if ticket.requester_id != principal.id and not is_approver(principal, self.settings):
            raise Forbidden("You cannot view this request.")
        events: list[AuditEventOut] = self.store.events(ticket_id)
        return TicketDetail(ticket=ticket, audit=events)


async def build_agent(
    settings: Settings,
    pipeline: RAGPipeline,
    stack: AsyncExitStack,
    support_client: SupportApiClient | None = None,
) -> AgentService:
    """Create the agent with its persistent memory (SQLite) and audit store. Resources are released
    when ``stack`` closes."""
    if pipeline.llm is None:
        raise RuntimeError("The agent needs a language model; the pipeline was built without one.")
    if settings.checkpoint_backend == "sqlite":
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpointer = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_path)))
    else:
        from langgraph.checkpoint.memory import InMemorySaver

        checkpointer = InMemorySaver()
    store = AuditStore(settings.audit_db_path)
    stack.callback(store.close)
    key = settings.support_api_key.get_secret_value() if settings.support_api_key else None
    client = support_client or SupportApiClient(
        settings.support_api_url, key, timeout=settings.support_api_timeout_s, retries=settings.support_api_retries
    )
    router_llm = build_llm(settings, model=settings.router_model) if settings.router_model else pipeline.llm
    deps = AgentDeps(
        settings=settings,
        pipeline=pipeline,
        llm=pipeline.llm,
        router_llm=router_llm,
        tools=build_tools(client),
        store=store,
    )
    return AgentService(build_graph(deps, checkpointer), store, settings)
