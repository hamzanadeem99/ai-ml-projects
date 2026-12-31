"""The product layer: chat page, branding, security headers, CORS, rate limiting, feedback, metrics."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from enterprise_rag import __version__
from enterprise_rag.api import create_app
from enterprise_rag.config import Settings
from tests.conftest import ROOT
from tests.fakes import FakeLLM, cited

NOT_ANSWERABLE = {"answerable": False, "answer": "", "citations": []}


@pytest.fixture
def build(make_pipeline, tmp_path):
    """Factory: a TestClient for an app with the given settings and a scripted model."""

    def factory(llm=None, clock=None, **settings) -> TestClient:
        settings.setdefault("feedback_file", tmp_path / "feedback.jsonl")
        options = Settings(_env_file=None, **settings)
        extra = {"clock": clock} if clock else {}
        return TestClient(create_app(pipeline=make_pipeline(llm or FakeLLM(cited())), settings=options, **extra))

    return factory


def ask(client, question="How many days of annual leave do I get?", **kwargs):
    return client.post("/v1/chat", json={"question": question}, **kwargs)


# ---- the chat page ---------------------------------------------------------------------------


def test_root_serves_the_chat_page_with_security_headers(build):
    response = build().get("/")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/html")
    assert 'id="app-name"' in response.text and "/static/chat.js" in response.text
    policy = response.headers["content-security-policy"]
    assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-request-id"]


def test_static_assets_are_served(build):
    client = build()
    assert "use strict" in client.get("/static/chat.js").text
    assert "--accent" in client.get("/static/chat.css").text


def test_branding_and_access_mode_come_from_settings(build):
    config = build(app_name="Acme Assistant", welcome_message="Ask about the Acme handbook.").get("/ui/config").json()
    assert config["app_name"] == "Acme Assistant" and config["welcome_message"] == "Ask about the Acme handbook."
    assert config["requires_key"] is False
    assert build(api_keys={"k": ["all"]}).get("/ui/config").json()["requires_key"] is True


@pytest.mark.parametrize(
    "brand, ink", [("#0f766e", "#ffffff"), ("#1e3a8a", "#ffffff"), ("#fde047", "#111111"), ("#ffffff", "#111111")]
)
def test_theme_uses_the_brand_colour_and_readable_button_text(build, brand, ink):
    css = build(brand_color=brand).get("/ui/theme.css")
    assert css.headers["content-type"].startswith("text/css")
    assert f"--accent: {brand};" in css.text and f"--accent-ink: {ink};" in css.text


def test_embedding_in_an_iframe_is_opt_in(build):
    assert "frame-ancestors 'none'" in build().get("/").headers["content-security-policy"]
    allowed = build(frame_ancestors="https://www.client.example").get("/")
    assert "frame-ancestors https://www.client.example" in allowed.headers["content-security-policy"]
    assert "frame-ancestors 'self'" in build(frame_ancestors="self").get("/").headers["content-security-policy"]


def test_api_responses_are_not_cached(build):
    assert ask(build()).headers["cache-control"] == "no-store"


def test_interactive_docs_can_be_switched_off(build):
    on, off = build(), build(enable_docs=False)
    assert on.get("/docs").status_code == 200 and on.get("/openapi.json").status_code == 200
    assert all(off.get(path).status_code == 404 for path in ("/docs", "/redoc", "/openapi.json"))
    assert ask(off).status_code == 200  # the API itself is unaffected


def test_health_reports_version_and_index_age(build):
    body = build().get("/healthz").json()
    assert body["status"] == "ok" and body["version"] == __version__ and body["index_created_at"]


# ---- CORS ------------------------------------------------------------------------------------


def test_only_listed_origins_may_call_the_api_from_a_browser(build):
    client = build(cors_origins="https://www.client.example, https://app.client.example")
    ok = client.post("/v1/chat", json={"question": "leave?"}, headers={"Origin": "https://www.client.example"})
    assert ok.headers["access-control-allow-origin"] == "https://www.client.example"
    other = client.post("/v1/chat", json={"question": "leave?"}, headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers

    preflight = client.options(
        "/v1/chat",
        headers={
            "Origin": "https://app.client.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )
    assert preflight.status_code == 200
    assert "x-api-key" in preflight.headers["access-control-allow-headers"].lower()


def test_no_cors_headers_unless_configured(build):
    response = ask(build(), headers={"Origin": "https://www.client.example"})
    assert "access-control-allow-origin" not in response.headers


# ---- rate limiting ---------------------------------------------------------------------------


class Clock:
    now = 5000.0

    def __call__(self):
        return self.now


def test_rate_limit_returns_429_with_retry_after_and_recovers(build):
    clock = Clock()
    client = build(clock=clock, rate_limit_per_minute=2)
    assert [ask(client).status_code for _ in range(2)] == [200, 200]
    limited = ask(client)
    assert limited.status_code == 429 and limited.headers["retry-after"] == "30"
    assert "Try again in 30 seconds" in limited.json()["detail"]
    clock.now += 30
    assert ask(client).status_code == 200


def test_each_api_key_has_its_own_budget(build):
    client = build(clock=Clock(), rate_limit_per_minute=1, api_keys={"key-a": ["all"], "key-b": ["all"]})
    assert ask(client, headers={"X-API-Key": "key-a"}).status_code == 200
    assert ask(client, headers={"X-API-Key": "key-a"}).status_code == 429
    assert ask(client, headers={"X-API-Key": "key-b"}).status_code == 200


def test_rate_limit_can_be_disabled(build):
    client = build(rate_limit_per_minute=0)
    assert all(ask(client).status_code == 200 for _ in range(40))


# ---- feedback --------------------------------------------------------------------------------


def read_feedback(tmp_path):
    return [json.loads(line) for line in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()]


def test_feedback_is_stored_without_question_text_by_default(build, tmp_path):
    client = build()
    request_id = ask(client).json()["request_id"]
    response = client.post(
        "/v1/feedback",
        json={"request_id": request_id, "rating": "down", "comment": "wrong section", "question": "q", "answer": "a"},
    )
    assert response.status_code == 202
    [entry] = read_feedback(tmp_path)
    assert entry["request_id"] == request_id and entry["rating"] == "down" and entry["comment"] == "wrong section"
    assert "question" not in entry and "answer" not in entry


def test_question_and_answer_are_stored_only_when_enabled(build, tmp_path):
    client = build(log_questions=True)
    client.post("/v1/feedback", json={"request_id": "abc-1", "rating": "up", "question": "q?", "answer": "a."})
    [entry] = read_feedback(tmp_path)
    assert entry["question"] == "q?" and entry["answer"] == "a."


def test_feedback_can_be_switched_off(build, tmp_path):
    client = build(feedback_enabled=False)
    assert client.post("/v1/feedback", json={"request_id": "abc", "rating": "up"}).status_code == 202
    assert not (tmp_path / "feedback.jsonl").exists()


@pytest.mark.parametrize(
    "payload",
    [
        {"request_id": "abc", "rating": "meh"},
        {"request_id": "has spaces!", "rating": "up"},
        {"request_id": "", "rating": "up"},
        {"request_id": "abc", "rating": "up", "comment": "x" * 501},
    ],
)
def test_invalid_feedback_is_rejected(build, payload):
    assert build().post("/v1/feedback", json=payload).status_code == 422


def test_feedback_requires_the_api_key_when_auth_is_on(build):
    client = build(api_keys={"k": ["all"]})
    payload = {"request_id": "abc", "rating": "up"}
    assert client.post("/v1/feedback", json=payload).status_code == 401
    assert client.post("/v1/feedback", json=payload, headers={"X-API-Key": "k"}).status_code == 202


# ---- metrics ---------------------------------------------------------------------------------


def test_metrics_count_answers_refusals_and_http_traffic(build):
    llm = FakeLLM(lambda system, user: NOT_ANSWERABLE if "stock options" in user else cited())
    client = build(llm=llm, enable_metrics=True)
    ask(client)
    ask(client, "What is the policy on stock options for contractors?")
    client.post("/v1/feedback", json={"request_id": "abc", "rating": "up"})
    text = client.get("/metrics").text
    assert 'rag_requests_total{outcome="answered",reason="none"} 1.0' in text
    assert 'rag_requests_total{outcome="refused",reason="model_abstained"} 1.0' in text
    assert 'rag_http_requests_total{method="POST",route="/v1/chat",status="200"} 2.0' in text
    assert 'rag_feedback_total{rating="up"} 1.0' in text
    assert 'rag_stage_seconds_count{stage="retrieve"} 2.0' in text
    assert "rag_index_chunks " in text and "rag_index_created_timestamp_seconds " in text


def test_metrics_endpoint_is_off_by_default(build):
    assert build().get("/metrics").status_code == 404


def test_rate_limited_and_unavailable_requests_are_counted(build):
    from enterprise_rag.llm import LLMUnavailable

    client = build(llm=FakeLLM(LLMUnavailable("down")), enable_metrics=True, rate_limit_per_minute=1, clock=Clock())
    assert ask(client).status_code == 503
    assert ask(client).status_code == 429
    text = client.get("/metrics").text
    assert "rag_llm_unavailable_total 1.0" in text and "rag_rate_limited_total 1.0" in text


# ---- shipped page assets ---------------------------------------------------------------------


def test_chat_page_never_builds_html_from_server_text():
    script = (ROOT / "src" / "enterprise_rag" / "web" / "static" / "chat.js").read_text(encoding="utf-8")
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script and "document.write" not in script
    page = (ROOT / "src" / "enterprise_rag" / "web" / "index.html").read_text(encoding="utf-8")
    assert "<style" not in page and " onclick=" not in page and "<script>" not in page  # keeps the strict CSP working
