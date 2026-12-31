"""The agent's tools, as typed LangChain tools.

Read tools run immediately. Write tools are only ever invoked by the ``action_execute`` node, after a human
approved the exact draft: the language model proposes values as text, but it never calls a write tool itself.
Each tool validates its arguments with a Pydantic schema before anything leaves the process.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .models import ORDER_ID_PATTERN, TICKET_ID_PATTERN
from .support_client import SupportApiClient


class OrderArgs(BaseModel):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)


class TicketArgs(BaseModel):
    ticket_id: str = Field(pattern=TICKET_ID_PATTERN)


class CreateTicketArgs(BaseModel):
    team: str
    summary: str
    priority: str = "normal"
    requester_id: str
    related_ticket_id: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str


class SendEmailArgs(BaseModel):
    to: str
    subject: str
    body: str
    idempotency_key: str


class RefundArgs(BaseModel):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    amount: str
    reason: str
    requested_by: str
    idempotency_key: str


class LeaveArgs(BaseModel):
    employee_id: str
    leave_type: str
    start_date: str
    days: int
    reason: str | None = None
    idempotency_key: str


READ_ONLY = {"get_order_status", "get_ticket_status"}


def build_tools(client: SupportApiClient) -> dict[str, StructuredTool]:
    def get_order_status(order_id: str) -> dict[str, Any]:
        return client.get_order(order_id)

    def get_ticket_status(ticket_id: str) -> dict[str, Any]:
        return client.get_ticket(ticket_id)

    def create_ticket(idempotency_key: str, **payload: Any) -> dict[str, Any]:
        return client.create_ticket(payload, idempotency_key)

    def send_email(idempotency_key: str, **payload: Any) -> dict[str, Any]:
        return client.send_email(payload, idempotency_key)

    def issue_refund(idempotency_key: str, **payload: Any) -> dict[str, Any]:
        return client.create_refund(payload, idempotency_key)

    def submit_leave_request(idempotency_key: str, **payload: Any) -> dict[str, Any]:
        return client.create_leave_request(payload, idempotency_key)

    definitions = [
        (get_order_status, OrderArgs, "Look up an order: plan, amount paid, purchase date, refunds so far. Read-only."),
        (get_ticket_status, TicketArgs, "Look up a support ticket: status, team, assignee, last update. Read-only."),
        (create_ticket, CreateTicketArgs, "Create a support ticket for a team. Requires prior human approval."),
        (send_email, SendEmailArgs, "Queue an email to a team mailbox. Requires prior human approval."),
        (issue_refund, RefundArgs, "Refund part or all of an order. Requires prior human approval."),
        (submit_leave_request, LeaveArgs, "Submit a leave request to HR. Requires prior human approval."),
    ]
    return {
        func.__name__: StructuredTool.from_function(
            func=func, name=func.__name__, description=description, args_schema=schema
        )
        for func, schema, description in definitions
    }
