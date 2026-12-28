from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from enterprise_rag.api import create_app
from enterprise_rag.config import Settings
from enterprise_rag.llm import LLMUnavailable
from tests.fakes import FakeLLM, cited

SALARY_Q = "What is the base salary band for a Senior Software Engineer (L4)?"
NOT_ANSWERABLE = {"answerable": False, "answer": "", "citations": []}


def salary_llm() -> FakeLLM:
    return FakeLLM(lambda system, user: cited("$105,000 to $138,000 [S1].") if "$105,000" in user else NOT_ANSWERABLE)


def make_client(make_pipeline, llm, **settings) -> TestClient:
    app = create_app(pipeline=make_pipeline(llm), settings=Settings(_env_file=None, **settings))
    return TestClient(app)


def test_open_mode_answers_with_citations_and_a_request_id(make_pipeline):
    client = make_client(make_pipeline, FakeLLM(cited("24 days [S1].")))
    response = client.post("/v1/chat", json={"question": "How many days of annual leave do I get?"})
    body = response.json()
    assert response.status_code == 200 and body["answered"] is True
    assert body["citations"][0].keys() >= {"id", "doc_id", "title", "section", "snippet", "score"}
    assert "chunk_id" not in body["citations"][0]
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_safe_request_ids_are_echoed_and_unsafe_ones_replaced(make_pipeline):
    client = make_client(make_pipeline, FakeLLM(cited()))
    ok = client.post("/v1/chat", json={"question": "leave?"}, headers={"X-Request-ID": "trace-123"})
    assert ok.headers["X-Request-ID"] == "trace-123"
    bad = client.post("/v1/chat", json={"question": "leave?"}, headers={"X-Request-ID": "bad id\twith spaces"})
    assert re.fullmatch(r"[0-9a-f]{32}", bad.headers["X-Request-ID"])


def test_api_keys_are_enforced_when_configured(make_pipeline):
    keys = {"key-employee": ["all"], "key-hr": ["all", "hr-admin"]}
    client = make_client(make_pipeline, FakeLLM(cited()), api_keys=keys)
    payload = {"question": "leave?"}
    assert client.post("/v1/chat", json=payload).status_code == 401
    assert client.post("/v1/chat", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/v1/chat", json=payload, headers={"X-API-Key": "key-employee"}).status_code == 200


def test_groups_come_from_the_key_never_from_the_request(make_pipeline):
    keys = {"key-employee": ["all"], "key-hr": ["all", "hr-admin"]}
    client = make_client(make_pipeline, salary_llm(), api_keys=keys)

    employee = client.post(
        "/v1/chat",
        json={"question": SALARY_Q, "groups": ["hr-admin"]},  # an attempt to self-grant access
        headers={"X-API-Key": "key-employee"},
    ).json()
    assert employee["answered"] is False and employee["citations"] == []

    hr = client.post("/v1/chat", json={"question": SALARY_Q}, headers={"X-API-Key": "key-hr"}).json()
    assert hr["answered"] is True and hr["citations"][0]["doc_id"] == "compensation_bands_confidential.md"


def test_history_triggers_query_rewriting(make_pipeline):
    llm = FakeLLM(cited(), text_response="standalone query")
    client = make_client(make_pipeline, llm)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert client.post("/v1/chat", json={"question": "and sick leave?", "history": history}).status_code == 200
    assert len(llm.text_calls) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "x" * 2001},
        {"question": "ok", "history": [{"role": "system", "content": "hi"}]},
        {"question": "ok", "history": [{"role": "user", "content": "hi"}] * 21},
    ],
)
def test_invalid_requests_are_rejected(make_pipeline, payload):
    client = make_client(make_pipeline, FakeLLM(cited()))
    assert client.post("/v1/chat", json=payload).status_code == 422


def test_provider_outage_returns_503_not_a_fake_answer(make_pipeline):
    client = make_client(make_pipeline, FakeLLM(LLMUnavailable("provider down")))
    response = client.post("/v1/chat", json={"question": "leave?"})
    assert response.status_code == 503 and "temporarily unavailable" in response.json()["detail"]


def test_health_endpoint_reports_the_index(make_pipeline):
    body = make_client(make_pipeline, FakeLLM(cited())).get("/healthz").json()
    assert body["status"] == "ok" and body["chunks"] > 0 and body["embedder"].startswith("hash")
