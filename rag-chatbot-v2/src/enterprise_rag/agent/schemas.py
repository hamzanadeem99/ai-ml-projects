"""Request, response and streaming-event models.

These Pydantic models are the single source of truth for the API: FastAPI turns them into the OpenAPI
schema, and ``openapi-typescript`` turns that schema into the frontend's TypeScript types, so the two
sides cannot drift apart silently.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from .models import ActionType, ApiModel, CitationRef, Risk, TicketDraft, TicketStatus

ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"


class MessageOut(ApiModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    kind: Literal["text", "answer", "refusal", "tool_result", "action_result"] = "text"
    citations: list[CitationRef] = Field(default_factory=list)
    created_at: str


class DecisionOut(ApiModel):
    decision: Literal["approve", "reject"]
    approver_id: str
    comment: str = ""
    decided_at: str


class TicketOut(ApiModel):
    id: str
    thread_id: str
    action_type: ActionType
    title: str
    summary: str
    status: TicketStatus
    risk: Risk
    requester_id: str
    created_at: str
    updated_at: str
    draft: TicketDraft
    decision: DecisionOut | None = None
    result: dict[str, Any] | None = None


class AuditEventOut(ApiModel):
    ts: str
    actor: str
    event: str
    detail: dict[str, Any] = Field(default_factory=dict)


class TicketDetail(ApiModel):
    ticket: TicketOut
    audit: list[AuditEventOut]


class TicketList(ApiModel):
    tickets: list[TicketOut]


class FieldQuestion(ApiModel):
    field: str
    question: str


# ---- streaming events (Server-Sent Events from POST /chat/stream) --------------------------------


class StatusEvent(ApiModel):
    type: Literal["status"] = "status"
    node: str
    message: str


class AnswerEvent(ApiModel):
    type: Literal["answer"] = "answer"
    message: MessageOut
    answered: bool
    abstain_reason: str | None = None
    confidence: float = 0.0


class RefusalEvent(ApiModel):
    type: Literal["refusal"] = "refusal"
    message: MessageOut
    reason: str


class ToolResultEvent(ApiModel):
    type: Literal["tool_result"] = "tool_result"
    tool: str
    message: MessageOut
    data: dict[str, Any] = Field(default_factory=dict)


class NeedInfoEvent(ApiModel):
    type: Literal["need_info"] = "need_info"
    action_type: ActionType
    title: str
    questions: list[FieldQuestion]
    collected: dict[str, Any] = Field(default_factory=dict)


class ApprovalEvent(ApiModel):
    type: Literal["approval_required"] = "approval_required"
    ticket: TicketOut
    can_approve: bool


class DoneEvent(ApiModel):
    type: Literal["done"] = "done"
    thread_id: str
    status: Literal["completed", "awaiting_input", "awaiting_approval"]
    trace_id: str | None = None


class ErrorEvent(ApiModel):
    type: Literal["error"] = "error"
    code: Literal["approval_pending", "llm_unavailable", "rate_limited", "internal"]
    message: str
    retry_after: int | None = None


StreamEvent = Annotated[
    StatusEvent | AnswerEvent | RefusalEvent | ToolResultEvent | NeedInfoEvent | ApprovalEvent | DoneEvent | ErrorEvent,
    Field(discriminator="type"),
]
PendingInteraction = Annotated[NeedInfoEvent | ApprovalEvent, Field(discriminator="type")]


# ---- request and response bodies -----------------------------------------------------------------


class ChatStreamRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, pattern=ID_PATTERN)


class ApproveRequest(BaseModel):
    thread_id: str = Field(pattern=ID_PATTERN)
    action_id: str = Field(pattern=ID_PATTERN)
    decision: Literal["approve", "reject"]
    comment: str = Field(default="", max_length=500)


class ApproveResponse(ApiModel):
    status: TicketStatus
    message: str
    ticket: TicketOut


class MeResponse(ApiModel):
    id: str
    name: str
    groups: list[str]
    can_approve: bool


class ThreadOut(ApiModel):
    thread_id: str
    messages: list[MessageOut]
    pending: PendingInteraction | None = None
