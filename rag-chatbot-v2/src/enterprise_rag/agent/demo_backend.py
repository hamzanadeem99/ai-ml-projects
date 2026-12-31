"""A stand-in for a client's order, ticket, HR and email systems.

Run it with ``rag mock-support`` (or the ``demo`` compose profile) so the agent can be shown end to end
without a real integration. It behaves like a careful real system: writes honour ``Idempotency-Key``,
refunds cannot exceed what was paid, and an API key can be required. Point ``SUPPORT_API_URL`` at the
client's real system when you integrate.
"""

from __future__ import annotations

import secrets
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .. import __version__


class TicketIn(BaseModel):
    team: str
    summary: str
    priority: str = "normal"
    requester_id: str
    related_ticket_id: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)


class EmailIn(BaseModel):
    to: str
    subject: str
    body: str


class RefundIn(BaseModel):
    order_id: str
    amount: Decimal = Field(gt=0)
    reason: str
    requested_by: str


class LeaveIn(BaseModel):
    employee_id: str
    leave_type: str
    start_date: str
    days: int = Field(ge=1)
    reason: str | None = None


def _money(value: Decimal) -> str:
    return f"{value:.2f}"


class _Data:
    def __init__(self, clock: Callable[[], datetime]):
        now = clock()
        self.lock = threading.Lock()
        self.idempotent: dict[str, dict[str, Any]] = {}
        self.counters = {"ticket": 2002, "refund": 5000, "leave": 1000, "email": 9000}
        plan = "Atlas Business"
        self.orders: dict[str, dict[str, Any]] = {
            "ORD-1042": {
                "id": "ORD-1042",
                "customer": "Northwind Traders",
                "product": plan,
                "billing": "annual",
                "amount": Decimal("1188.00"),
                "currency": "USD",
                "status": "paid",
                "purchased_at": now - timedelta(days=12),
                "refunded": Decimal("0.00"),
            },
            "ORD-1017": {
                "id": "ORD-1017",
                "customer": "Contoso Retail",
                "product": plan,
                "billing": "monthly",
                "amount": Decimal("99.00"),
                "currency": "USD",
                "status": "paid",
                "purchased_at": now - timedelta(days=5),
                "refunded": Decimal("0.00"),
            },
            "ORD-0990": {
                "id": "ORD-0990",
                "customer": "Fabrikam Ltd",
                "product": plan,
                "billing": "annual",
                "amount": Decimal("1188.00"),
                "currency": "USD",
                "status": "paid",
                "purchased_at": now - timedelta(days=45),
                "refunded": Decimal("0.00"),
            },
        }
        self.tickets: dict[str, dict[str, Any]] = {
            "TCK-2001": {
                "id": "TCK-2001",
                "subject": "Connector credentials expired (ATL-4031)",
                "status": "open",
                "team": "it",
                "priority": "high",
                "assignee": "it-oncall",
                "updated_at": now - timedelta(hours=3),
                "last_update": "Waiting for the customer to re-authorize the data source.",
            },
            "TCK-2002": {
                "id": "TCK-2002",
                "subject": "Request for an invoice copy",
                "status": "resolved",
                "team": "finance",
                "priority": "normal",
                "assignee": "finance-desk",
                "updated_at": now - timedelta(days=2),
                "last_update": "Invoice sent to the customer.",
            },
        }

    def order_json(self, order: dict[str, Any]) -> dict[str, Any]:
        refunded = order["refunded"]
        status = (
            "refunded" if refunded >= order["amount"] else ("partially_refunded" if refunded > 0 else order["status"])
        )
        return {
            "id": order["id"],
            "customer": order["customer"],
            "product": order["product"],
            "billing": order["billing"],
            "amount": _money(order["amount"]),
            "currency": order["currency"],
            "status": status,
            "purchased_at": order["purchased_at"].isoformat(timespec="seconds"),
            "refunded_amount": _money(refunded),
            "days_since_purchase": (datetime.now(UTC) - order["purchased_at"]).days,
        }


def create_support_app(api_key: str | None = None, clock: Callable[[], datetime] | None = None) -> FastAPI:
    clock = clock or (lambda: datetime.now(UTC))
    data = _Data(clock)
    app = FastAPI(title="Demo support backend", version=__version__)

    def authorize(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and not secrets.compare_digest((x_api_key or "").encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    def once(scope: str, key: str | None, create: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Run a write at most once per Idempotency-Key and replay the stored response afterwards."""
        with data.lock:
            if key and f"{scope}:{key}" in data.idempotent:
                return data.idempotent[f"{scope}:{key}"]
            result = create()
            if key:
                data.idempotent[f"{scope}:{key}"] = result
            return result

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/orders/{order_id}", dependencies=[Depends(authorize)])
    def get_order(order_id: str) -> dict[str, Any]:
        order = data.orders.get(order_id)
        if order is None:
            raise HTTPException(status_code=404, detail=f"Order {order_id} was not found")
        return data.order_json(order)

    @app.get("/tickets/{ticket_id}", dependencies=[Depends(authorize)])
    def get_ticket(ticket_id: str) -> dict[str, Any]:
        ticket = data.tickets.get(ticket_id)
        if ticket is None:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} was not found")
        return {**ticket, "updated_at": ticket["updated_at"].isoformat(timespec="seconds")}

    @app.post("/tickets", status_code=201, dependencies=[Depends(authorize)])
    def create_ticket(body: TicketIn, idempotency_key: str | None = Header(default=None)) -> dict[str, Any]:
        def create() -> dict[str, Any]:
            data.counters["ticket"] += 1
            ticket_id = f"TCK-{data.counters['ticket']}"
            data.tickets[ticket_id] = {
                "id": ticket_id,
                "subject": body.summary[:120],
                "status": "open",
                "team": body.team,
                "priority": body.priority,
                "assignee": f"{body.team}-queue",
                "updated_at": clock(),
                "last_update": "Ticket created by the support assistant after human approval.",
            }
            return {"ticket_id": ticket_id, "status": "open", "team": body.team, "priority": body.priority}

        return once("ticket", idempotency_key, create)

    @app.post("/notifications/email", status_code=202, dependencies=[Depends(authorize)])
    def send_email(body: EmailIn, idempotency_key: str | None = Header(default=None)) -> dict[str, Any]:
        def create() -> dict[str, Any]:
            data.counters["email"] += 1
            return {"message_id": f"MSG-{data.counters['email']}", "status": "queued", "to": body.to}

        return once("email", idempotency_key, create)

    @app.post("/refunds", status_code=201, dependencies=[Depends(authorize)])
    def create_refund(body: RefundIn, idempotency_key: str | None = Header(default=None)) -> dict[str, Any]:
        def create() -> dict[str, Any]:
            order = data.orders.get(body.order_id)
            if order is None:
                raise HTTPException(status_code=404, detail=f"Order {body.order_id} was not found")
            remaining = order["amount"] - order["refunded"]
            if body.amount > remaining:
                raise HTTPException(
                    status_code=422,
                    detail=f"The refund exceeds what can still be refunded ({_money(remaining)} {order['currency']}).",
                )
            order["refunded"] += body.amount
            data.counters["refund"] += 1
            return {
                "refund_id": f"RF-{data.counters['refund']}",
                "order_id": order["id"],
                "amount": _money(body.amount),
                "currency": order["currency"],
                "status": "processed",
            }

        return once("refund", idempotency_key, create)

    @app.post("/leave-requests", status_code=201, dependencies=[Depends(authorize)])
    def create_leave(body: LeaveIn, idempotency_key: str | None = Header(default=None)) -> dict[str, Any]:
        def create() -> dict[str, Any]:
            data.counters["leave"] += 1
            return {
                "request_id": f"LV-{data.counters['leave']}",
                "status": "submitted",
                "leave_type": body.leave_type,
                "start_date": body.start_date,
                "days": body.days,
            }

        return once("leave", idempotency_key, create)

    return app
