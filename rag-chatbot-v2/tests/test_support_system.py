"""The integration layer: the demo support backend, the REST client, the typed tools, the action rules and the store."""

from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from enterprise_rag.agent.actions import ACTIONS, extraction_schema, normalise, validate
from enterprise_rag.agent.demo_backend import create_support_app
from enterprise_rag.agent.models import TicketDraft
from enterprise_rag.agent.store import AuditStore
from enterprise_rag.agent.support_client import SupportApiClient, SupportApiError
from enterprise_rag.agent.tools import build_tools
from tests.test_llm_adapters import http

TODAY = date(2026, 12, 28)


def demo(api_key=None) -> TestClient:
    return TestClient(create_support_app(api_key=api_key))


# ---- the demo backend behaves like a careful real system -------------------------------------------


def test_writes_are_idempotent_per_key():
    api = demo()
    body = {"team": "it", "summary": "VPN down", "requester_id": "u1"}
    first = api.post("/tickets", json=body, headers={"Idempotency-Key": "k1"}).json()
    again = api.post("/tickets", json=body, headers={"Idempotency-Key": "k1"}).json()
    other = api.post("/tickets", json=body, headers={"Idempotency-Key": "k2"}).json()
    assert first == again and first["ticket_id"] != other["ticket_id"]


def test_a_refund_cannot_exceed_what_was_paid_and_is_replayed_safely():
    api = demo()
    body = {"order_id": "ORD-1042", "amount": "1000.00", "reason": "mistake", "requested_by": "u1"}
    assert api.post("/refunds", json=body, headers={"Idempotency-Key": "r1"}).status_code == 201
    assert (
        api.post("/refunds", json=body, headers={"Idempotency-Key": "r1"}).status_code == 201
    )  # replay, no second refund
    assert api.get("/orders/ORD-1042").json()["refunded_amount"] == "1000.00"
    too_much = api.post("/refunds", json={**body, "amount": "500.00"}, headers={"Idempotency-Key": "r2"})
    assert too_much.status_code == 422 and "188.00" in too_much.json()["detail"]
    assert api.post("/refunds", json={**body, "order_id": "ORD-0000"}).status_code == 404


def test_the_demo_backend_can_require_an_api_key():
    api = demo(api_key="secret")
    assert api.get("/orders/ORD-1042").status_code == 401
    assert api.get("/orders/ORD-1042", headers={"X-API-Key": "secret"}).status_code == 200
    assert api.get("/healthz").status_code == 200


# ---- the REST client -------------------------------------------------------------------------------


def scripted(*responses):
    """A client whose server returns the given responses in order, recording the pauses between attempts."""
    queue, pauses, seen = list(responses), [], []

    def handler(request):
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return http.Response(item, json={"detail": "boom"} if item >= 400 else {"ok": True})

    import httpx

    transport = httpx.MockTransport(lambda request: _to_httpx(handler(request)))
    client = SupportApiClient(
        "http://x", http_client=httpx.Client(transport=transport, base_url="http://x"), retries=2, sleep=pauses.append
    )
    return client, pauses, seen


def _to_httpx(response):
    import httpx

    return httpx.Response(response.status_code, json=response.json())


def test_transient_failures_are_retried_with_backoff_and_then_succeed():
    client, pauses, seen = scripted(503, 429, 200)
    assert client.get_order("ORD-1042") == {"ok": True}
    assert len(seen) == 3 and pauses == [0.25, 0.5]


def test_persistent_failures_surface_a_readable_error():
    client, _, seen = scripted(503, 503, 503)
    with pytest.raises(SupportApiError, match="boom") as error:
        client.get_order("ORD-1042")
    assert error.value.status == 503 and len(seen) == 3


def test_client_errors_are_not_retried():
    client, pauses, seen = scripted(404)
    with pytest.raises(SupportApiError) as error:
        client.get_order("ORD-1042")
    assert error.value.status == 404 and len(seen) == 1 and pauses == []


def test_an_unreachable_system_is_reported_plainly():
    import httpx

    client, _, _ = scripted(httpx.ConnectError("refused"), httpx.ConnectError("refused"), httpx.ConnectError("refused"))
    with pytest.raises(SupportApiError, match="unreachable"):
        client.get_ticket("TCK-2001")


def test_writes_send_the_idempotency_key():
    client, _, seen = scripted(200)
    client.create_refund({"order_id": "ORD-1042"}, idempotency_key="thread:action")
    assert seen[0].headers["idempotency-key"] == "thread:action"


# ---- typed tools -----------------------------------------------------------------------------------


def test_tools_validate_their_arguments_before_anything_is_sent():
    tools = build_tools(SupportApiClient("http://testserver", http_client=demo(), sleep=lambda s: None))
    assert tools["get_order_status"].invoke({"order_id": "ORD-1042"})["billing"] == "annual"
    with pytest.raises(ValidationError):
        tools["get_order_status"].invoke({"order_id": "1042; DROP TABLE"})
    with pytest.raises(ValidationError):
        tools["issue_refund"].invoke({"order_id": "ORD-1042", "amount": "5"})  # missing reason and idempotency key
    assert {name for name in tools} == {
        "get_order_status",
        "get_ticket_status",
        "create_ticket",
        "send_email",
        "issue_refund",
        "submit_leave_request",
    }


# ---- turning free text into valid fields -----------------------------------------------------------


def test_extracted_values_are_cleaned_and_unusable_ones_are_dropped():
    refund = ACTIONS["refund"]
    cleaned = normalise(refund, {"order_id": "order ord-1042 please", "amount": "$1,188.50 USD", "reason": " mistake "})
    assert cleaned == {"order_id": "ORD-1042", "amount": "1188.50", "reason": "mistake"}
    assert normalise(ACTIONS["request_leave"], {"days": "about 4 days", "leave_type": "Sick"}) == {
        "days": "4",
        "leave_type": "sick",
    }
    assert normalise(ACTIONS["escalate_ticket"], {"team": "marketing", "summary": ""}) == {}  # not a team we know


def test_validation_names_the_fields_that_are_missing_or_wrong():
    leave = ACTIONS["request_leave"]
    assert validate(leave, {"days": "4"}, TODAY)[1] == ["start_date"]
    assert validate(leave, {"days": "0", "start_date": "2026-12-30"}, TODAY)[1] == ["days"]
    assert validate(leave, {"days": "2", "start_date": "2026-12-01"}, TODAY)[1] == ["start_date"]  # in the past
    model, problems = validate(leave, {"days": "2", "start_date": "2026-12-30"}, TODAY)
    assert problems == [] and model.days == 2 and model.leave_type == "annual"
    assert validate(ACTIONS["refund"], {"order_id": "ORD-1042", "amount": "10.555", "reason": "x" * 3}, TODAY)[1] == [
        "amount"
    ]


def test_the_extraction_schema_works_in_every_structured_output_mode():
    for spec in ACTIONS.values():
        schema = extraction_schema(spec)
        assert schema["additionalProperties"] is False and set(schema["required"]) == set(schema["properties"])
        assert all(prop["type"] == "string" for prop in schema["properties"].values())  # no nullable types needed
    assert extraction_schema(ACTIONS["escalate_ticket"])["properties"]["team"]["enum"] == [
        "it",
        "hr",
        "finance",
        "support",
        "",
    ]


def test_only_actions_that_change_something_need_approval():
    assert {name for name, spec in ACTIONS.items() if spec.writes} == {"escalate_ticket", "request_leave", "refund"}
    assert ACTIONS["refund"].risk == "high"


# ---- the audit store -------------------------------------------------------------------------------


def draft(ticket_id="id000001", thread="thread-0001") -> TicketDraft:
    from datetime import UTC, datetime

    from enterprise_rag.agent.models import DraftContext

    return TicketDraft(
        action_id=ticket_id,
        thread_id=thread,
        action_type="refund",
        title="Refund",
        summary="s",
        fields={"amount": "1.00"},
        risk="high",
        context=DraftContext(question="q"),
        created_at=datetime(2026, 12, 28, tzinfo=UTC),
    )


def test_a_ticket_can_be_claimed_by_exactly_one_decision():
    store = AuditStore(":memory:")
    store.create_ticket(draft(), requester_id="alice")
    assert store.claim("id000001", "boss", "approve", "") is True
    assert store.claim("id000001", "other", "reject", "") is False  # too late
    ticket = store.get_ticket("id000001")
    assert ticket.status == "approved" and ticket.decision.approver_id == "boss"
    store.finish("id000001", "executed", {"refund": "RF-1"})
    assert [e.event for e in store.events("id000001")] == ["drafted", "approved", "executed"]


def test_the_store_survives_a_restart(tmp_path):
    path = tmp_path / "audit.sqlite"
    first = AuditStore(path)
    first.create_ticket(draft(), requester_id="alice")
    first.ensure_thread("thread-0001", "alice")
    first.close()
    second = AuditStore(path)
    assert second.get_ticket("id000001").requester_id == "alice" and second.thread_owner("thread-0001") == "alice"
    assert second.ensure_thread("thread-0001", "mallory") is False


def test_tickets_are_listed_newest_first_and_filtered():
    store = AuditStore(":memory:")
    for n in (1, 2, 3):
        store.create_ticket(draft(f"id00000{n}"), requester_id="alice" if n < 3 else "bob")
    assert [t.id for t in store.list_tickets()] == ["id000003", "id000002", "id000001"]
    assert [t.id for t in store.list_tickets(requester_id="alice")] == ["id000002", "id000001"]
    store.claim("id000001", "boss", "reject", "no")
    assert [t.id for t in store.list_tickets(status="pending_approval")] == ["id000003", "id000002"]
