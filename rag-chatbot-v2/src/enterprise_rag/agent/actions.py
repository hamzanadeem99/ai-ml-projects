"""The catalogue of actions the agent can propose, and how free text becomes valid fields.

To add an action for a client: define a ``*Fields`` model in ``models.py``, add an ``ActionSpec`` here
(with the questions to ask for missing fields and its risk level), and add the tool that executes it in
``tools.py``. Nothing else in the graph changes.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel, ValidationError

from .models import (
    EscalateFields,
    LeaveFields,
    OrderStatusFields,
    RefundFields,
    TicketStatusFields,
)


@dataclass(frozen=True)
class ActionSpec:
    type: str
    title: str
    model: type[BaseModel]
    risk: str  # low | medium | high; shown to the approver
    writes: bool  # True = changes a business system, so a human must approve first
    questions: dict[str, str]  # what to ask when a required field is missing or invalid
    help: dict[str, str]  # one line per field, given to the model that extracts values
    extra_checks: Callable[[Any, date], list[str]] | None = None


def _leave_checks(model: LeaveFields, today: date) -> list[str]:
    return ["start_date"] if model.start_date < today else []


ACTIONS: dict[str, ActionSpec] = {
    "escalate_ticket": ActionSpec(
        type="escalate_ticket",
        title="Escalate to a team",
        model=EscalateFields,
        risk="low",
        writes=True,
        questions={
            "team": "Which team should handle this: IT, HR, Finance or Support?",
            "summary": "Please describe the problem in a sentence or two.",
        },
        help={
            "team": "The team that should handle it: it, hr, finance or support",
            "summary": "A short description of the problem to escalate",
            "priority": "low, normal, high or urgent",
            "related_ticket_id": "An existing ticket id such as TCK-2001, only if the user mentioned one",
        },
    ),
    "request_leave": ActionSpec(
        type="request_leave",
        title="Request leave",
        model=LeaveFields,
        risk="medium",
        writes=True,
        questions={
            "start_date": "What date should the leave start?",
            "days": "How many days of leave do you need?",
        },
        help={
            "leave_type": "annual, sick, parental or bereavement (annual if the user just says leave or time off)",
            "start_date": "The first day of leave as YYYY-MM-DD",
            "days": "The number of days, digits only",
            "reason": "The reason, only if the user gave one",
        },
        extra_checks=_leave_checks,
    ),
    "refund": ActionSpec(
        type="refund",
        title="Refund request",
        model=RefundFields,
        risk="high",
        writes=True,
        questions={
            "order_id": "Which order should be refunded? (for example ORD-1042)",
            "amount": "How much should be refunded?",
            "reason": "What is the reason for the refund?",
        },
        help={
            "order_id": "The order id, for example ORD-1042",
            "amount": "The amount to refund, digits and decimal point only",
            "reason": "Why the customer wants a refund",
        },
    ),
    "order_status": ActionSpec(
        type="order_status",
        title="Check order status",
        model=OrderStatusFields,
        risk="low",
        writes=False,
        questions={"order_id": "Which order? (for example ORD-1042)"},
        help={"order_id": "The order id, for example ORD-1042"},
    ),
    "ticket_status": ActionSpec(
        type="ticket_status",
        title="Check ticket status",
        model=TicketStatusFields,
        risk="low",
        writes=False,
        questions={"ticket_id": "Which ticket? (for example TCK-2001)"},
        help={"ticket_id": "The ticket id, for example TCK-2001"},
    ),
}


def _literal_values(annotation: Any) -> list[str] | None:
    if get_origin(annotation) is Literal:
        return [str(value) for value in get_args(annotation)]
    for argument in get_args(annotation):
        values = _literal_values(argument)
        if values:
            return values
    return None


def extraction_schema(spec: ActionSpec) -> dict[str, Any]:
    """JSON schema for the extraction call. Every field is a string and an empty string means "not given",
    which every provider's structured-output mode supports (no nullable types needed)."""
    properties: dict[str, Any] = {}
    for name, info in spec.model.model_fields.items():
        prop: dict[str, Any] = {"type": "string", "description": spec.help.get(name, name)}
        allowed = _literal_values(info.annotation)
        if allowed:
            prop["enum"] = [*allowed, ""]
        properties[name] = prop
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


_FIRST_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _normalise_value(name: str, value: str, allowed: list[str] | None) -> str:
    text = value.strip()
    if not text:
        return ""
    if allowed:
        return text.lower() if text.lower() in allowed else ""
    if name == "order_id":
        found = re.search(r"ORD-\d{3,8}", text, flags=re.IGNORECASE)
        return found.group(0).upper() if found else ""
    if name in {"ticket_id", "related_ticket_id"}:
        found = re.search(r"TCK-\d{3,8}", text, flags=re.IGNORECASE)
        return found.group(0).upper() if found else ""
    if name == "amount":
        found = _FIRST_NUMBER.search(text.replace(",", ""))
        return found.group(0) if found else ""
    if name == "days":
        found = re.search(r"\d+", text)
        return found.group(0) if found else ""
    return text


def normalise(spec: ActionSpec, raw: dict[str, Any]) -> dict[str, str]:
    """Clean what the model extracted; anything unusable is dropped so it is asked for again."""
    cleaned: dict[str, str] = {}
    for name, info in spec.model.model_fields.items():
        value = _normalise_value(name, str(raw.get(name) or ""), _literal_values(info.annotation))
        if value:
            cleaned[name] = value
    return cleaned


def validate(spec: ActionSpec, collected: dict[str, str], today: date) -> tuple[BaseModel | None, list[str]]:
    """Return the validated model, or the names of the fields that are missing or invalid."""
    try:
        model = spec.model.model_validate(collected)
    except ValidationError as exc:
        return None, list(dict.fromkeys(str(error["loc"][0]) for error in exc.errors() if error["loc"]))
    problems = spec.extra_checks(model, today) if spec.extra_checks else []
    return (None, problems) if problems else (model, [])


def question_for(spec: ActionSpec, field: str) -> str:
    return spec.questions.get(field, f"Please check the value for {field.replace('_', ' ')}.")


def title_for(spec: ActionSpec, fields: dict[str, Any]) -> str:
    if spec.type == "refund":
        return f"Refund {fields['amount']} for {fields['order_id']}"
    if spec.type == "request_leave":
        return f"{fields['days']} day(s) of {fields['leave_type']} leave from {fields['start_date']}"
    if spec.type == "escalate_ticket":
        return f"Escalate to {str(fields['team']).upper()}: {str(fields['summary'])[:60]}"
    return spec.title
