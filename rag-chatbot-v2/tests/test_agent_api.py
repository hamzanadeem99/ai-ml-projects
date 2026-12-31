"""The agent's HTTP layer: Server-Sent Events, approvals, tickets, auth, rate limits and the OpenAPI contract."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from enterprise_rag.api import create_app

KEYS = {"k-alice": ["all"], "k-bob": ["all"], "k-boss": ["all", "approver"]}
ALICE, BOB, BOSS = ({"X-API-Key": key} for key in ("k-alice", "k-bob", "k-boss"))
REFUND = "Refund $100.00 for ORD-1042 because the invoice was wrong"


def events_of(response) -> list[dict]:
    out = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        out.append({"sse_event": fields["event"], **json.loads(fields["data"])})
    return out


@pytest.fixture
def api(make_env):
    def factory(keyed: bool = True, **overrides) -> TestClient:
        if keyed:
            overrides = {"api_keys": KEYS, "approver_groups": "approver", **overrides}
        env = make_env(**overrides)
        return TestClient(create_app(pipeline=env.pipeline, settings=env.settings, agent=env.service))

    return factory


def stream(client, message, headers=ALICE, thread_id=None):
    body = {"message": message, **({"thread_id": thread_id} if thread_id else {})}
    return client.post("/chat/stream", json=body, headers=headers)


def test_chat_stream_returns_typed_server_sent_events(api):
    response = stream(api(), "How many days of annual leave do I get?")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    events = events_of(response)
    assert [e["type"] for e in events] == ["status", "answer", "done"]
    assert all(e["sse_event"] == e["type"] for e in events)  # the SSE event name is the event type
    assert events[1]["message"]["citations"][0]["id"] == "S1"
    assert response.headers["x-thread-id"] == events[-1]["thread_id"]
    assert response.headers["cache-control"] == "no-cache, no-transform"


def test_stream_needs_a_key_and_validates_its_input(api):
    client = api()
    assert client.post("/chat/stream", json={"message": "hi"}).status_code == 401
    assert stream(client, "").status_code == 422
    assert stream(client, "hi", thread_id="bad id!").status_code == 422
    assert stream(client, "x" * 2001).status_code == 422


def test_the_stream_is_rate_limited(api):
    client = api(rate_limit_per_minute=1)
    assert stream(client, "How many days of annual leave do I get?").status_code == 200
    limited = stream(client, "How many days of annual leave do I get?")
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) >= 1


def test_the_whole_approval_flow_over_http(api):
    client = api()
    events = events_of(stream(client, REFUND))
    approval = next(e for e in events if e["type"] == "approval_required")
    ticket = approval["ticket"]
    assert approval["can_approve"] is False and ticket["status"] == "pending_approval" and ticket["risk"] == "high"

    body = {"thread_id": ticket["thread_id"], "action_id": ticket["id"], "decision": "approve", "comment": "ok"}
    assert client.post("/actions/approve", json=body, headers=ALICE).status_code == 403  # not an approver
    assert client.post("/actions/approve", json=body).status_code == 401
    assert [t["id"] for t in client.get("/tickets?scope=pending", headers=BOSS).json()["tickets"]] == [ticket["id"]]
    assert client.get("/tickets?scope=pending", headers=ALICE).status_code == 403

    approved = client.post("/actions/approve", json=body, headers=BOSS)
    assert approved.status_code == 200
    assert approved.json()["status"] == "executed" and "RF-5001" in approved.json()["message"]
    assert client.post("/actions/approve", json=body, headers=BOSS).status_code == 409  # decided only once

    mine = client.get("/tickets", headers=ALICE).json()["tickets"]
    assert [(t["id"], t["status"]) for t in mine] == [(ticket["id"], "executed")]
    detail = client.get(f"/tickets/{ticket['id']}", headers=ALICE).json()
    assert [e["event"] for e in detail["audit"]] == ["drafted", "approved", "executed"]
    assert detail["ticket"]["decision"]["comment"] == "ok"
    assert client.get(f"/tickets/{ticket['id']}", headers=BOB).status_code == 403
    assert client.get("/tickets/unknown-ticket", headers=ALICE).status_code == 404


def test_missing_details_are_collected_over_two_requests(api):
    client = api()
    first = events_of(stream(client, "Request leave for 4 days"))
    assert [e["type"] for e in first][-2:] == ["need_info", "done"] and first[-1]["status"] == "awaiting_input"
    thread = first[-1]["thread_id"]
    second = events_of(stream(client, "starting 2026-12-30", thread_id=thread))
    assert next(e for e in second if e["type"] == "approval_required")["ticket"]["title"].startswith("4 day(s)")


def test_a_second_message_during_a_pending_approval_is_explained(api):
    client = api()
    thread = events_of(stream(client, REFUND))[-1]["thread_id"]
    again = events_of(stream(client, "hello?", thread_id=thread))
    assert again[0]["type"] == "error" and again[0]["code"] == "approval_pending"


def test_threads_can_be_restored_and_belong_to_their_owner(api):
    client = api()
    events = events_of(stream(client, REFUND))
    thread = events[-1]["thread_id"]
    restored = client.get(f"/threads/{thread}", headers=ALICE).json()
    assert [m["role"] for m in restored["messages"]] == ["user"] and restored["pending"]["type"] == "approval_required"
    assert client.get(f"/threads/{thread}", headers=BOB).status_code == 403
    assert stream(client, "hi", headers=BOB, thread_id=thread).status_code == 403
    assert client.get("/threads/no-such-thread", headers=ALICE).status_code == 404


def test_me_tells_the_ui_whether_the_caller_can_approve(api):
    client = api()
    assert client.get("/me", headers=BOSS).json()["can_approve"] is True
    assert client.get("/me", headers=ALICE).json() == {
        "id": client.get("/me", headers=ALICE).json()["id"],
        "name": "api-key",
        "groups": ["all"],
        "can_approve": False,
    }


def test_the_agent_can_be_switched_off(make_env):
    env = make_env(agent_enabled=False)
    client = TestClient(create_app(pipeline=env.pipeline, settings=env.settings))
    assert stream(client, "hi", headers={}).status_code == 503
    assert client.post("/v1/chat", json={"question": "How many days of annual leave do I get?"}).status_code == 200


def test_agent_activity_is_counted_in_the_metrics(api):
    client = api(enable_metrics=True)
    ticket = next(e for e in events_of(stream(client, REFUND)) if e["type"] == "approval_required")["ticket"]
    body = {"thread_id": ticket["thread_id"], "action_id": ticket["id"], "decision": "reject"}
    client.post("/actions/approve", json=body, headers=BOSS)
    text = client.get("/metrics").text
    assert 'rag_agent_events_total{type="approval_required"} 1.0' in text
    assert 'rag_agent_decisions_total{decision="reject",status="rejected"} 1.0' in text


def test_the_openapi_schema_documents_the_stream_and_every_event(api):
    schema = api(keyed=False).app.openapi()
    paths = schema["paths"]
    assert {
        "/chat/stream",
        "/actions/approve",
        "/tickets",
        "/tickets/{ticket_id}",
        "/threads/{thread_id}",
        "/me",
    } <= set(paths)
    ok = paths["/chat/stream"]["post"]["responses"]["200"]["content"]["text/event-stream"]["schema"]
    assert ok == {"$ref": "#/components/schemas/StreamEvent"}
    union = schema["components"]["schemas"]["StreamEvent"]
    assert {ref["$ref"].rsplit("/", 1)[1] for ref in union["oneOf"]} == {
        "StatusEvent",
        "AnswerEvent",
        "RefusalEvent",
        "ToolResultEvent",
        "NeedInfoEvent",
        "ApprovalEvent",
        "DoneEvent",
        "ErrorEvent",
    }
    assert union["discriminator"]["propertyName"] == "type"
