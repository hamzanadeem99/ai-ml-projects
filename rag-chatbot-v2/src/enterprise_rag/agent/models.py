"""Domain models for the support agent.

Every value that will reach a business system (a ticket, a refund, a leave request) passes through one
of the ``*Fields`` models below. They are the contract between the language model, which only proposes
values as text, and the code that executes actions: nothing is sent to a REST API unless it validates.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RouteName = Literal["policy_question", "needs_ticket_escalation", "out_of_scope"]
ActionType = Literal["escalate_ticket", "request_leave", "refund", "order_status", "ticket_status"]
Risk = Literal["low", "medium", "high"]
TicketStatus = Literal["pending_approval", "approved", "rejected", "executed", "failed"]

ORDER_ID_PATTERN = r"^ORD-\d{3,8}$"
TICKET_ID_PATTERN = r"^TCK-\d{3,8}$"


class ApiModel(BaseModel):
    """Base of every model the server sends. Fields that have a default are still always present in the
    response, so the schema (and the generated TypeScript types) must say they are required."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


class RouteDecision(BaseModel):
    route: RouteName
    action_type: ActionType | None = None
    reason: str = ""


# ---- the fields of each action -------------------------------------------------------------------


class EscalateFields(BaseModel):
    team: Literal["it", "hr", "finance", "support"]
    summary: str = Field(min_length=5, max_length=500)
    priority: Literal["low", "normal", "high", "urgent"] = "normal"
    related_ticket_id: str | None = Field(default=None, pattern=TICKET_ID_PATTERN)


class LeaveFields(BaseModel):
    leave_type: Literal["annual", "sick", "parental", "bereavement"] = "annual"
    start_date: date
    days: int = Field(ge=1, le=60)
    reason: str | None = Field(default=None, max_length=300)


class RefundFields(BaseModel):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    amount: Decimal = Field(gt=0, le=100000, decimal_places=2)
    reason: str = Field(min_length=3, max_length=300)


class OrderStatusFields(BaseModel):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)


class TicketStatusFields(BaseModel):
    ticket_id: str = Field(pattern=TICKET_ID_PATTERN)


# ---- what a human reviews ------------------------------------------------------------------------


class CitationRef(ApiModel):
    id: str
    doc_id: str
    title: str
    section: str
    page: int | None = None
    snippet: str


class MessageRef(ApiModel):
    role: Literal["user", "assistant"]
    content: str


class RetrievalContext(ApiModel):
    answered: bool
    abstain_reason: str | None = None
    confidence: float
    doc_ids: list[str] = Field(default_factory=list)


class DraftContext(ApiModel):
    """Everything the approver needs to decide without asking the requester again."""

    question: str
    conversation: list[MessageRef] = Field(default_factory=list)
    retrieval: RetrievalContext | None = None


class EmailDraft(ApiModel):
    to: str
    subject: str
    body: str


class PolicyNote(ApiModel):
    """The relevant policy, answered by the RAG pipeline with citations, shown next to the request."""

    text: str
    citations: list[CitationRef] = Field(default_factory=list)


class TicketDraft(ApiModel):
    action_id: str
    thread_id: str
    action_type: ActionType
    title: str
    summary: str
    fields: dict[str, Any]
    risk: Risk
    requires_approval: bool = True
    email: EmailDraft | None = None
    policy_note: PolicyNote | None = None
    order: dict[str, Any] | None = None  # facts fetched from the order system (refunds)
    context: DraftContext
    created_at: datetime
