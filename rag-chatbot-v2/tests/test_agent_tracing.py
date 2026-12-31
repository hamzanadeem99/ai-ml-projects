"""Tracing: node spans nest under the request span, model calls carry token usage, content stays out by default."""

from __future__ import annotations

import json
import logging

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from enterprise_rag import tracing
from enterprise_rag.config import Settings
from enterprise_rag.llm import AnthropicLLM
from enterprise_rag.logging_setup import JsonFormatter
from enterprise_rag.prompts import ANSWER_SCHEMA
from tests.agent_helpers import ALICE, BOSS, approve, draft_of, turn
from tests.test_llm_adapters import anthropic_message, client, http

QUESTION = "How many days of annual leave do I get?"


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    tracing.activate(tracing.build_tracing(Settings(_env_file=None), exporter=exporter))
    yield lambda: {s.name: s for s in exporter.get_finished_spans()}
    tracing.deactivate()


def test_every_node_and_pipeline_stage_is_a_child_of_the_turn_span(make_env, spans):
    turn(make_env(), ALICE, QUESTION)
    found = spans()
    root, router, rag, ask = (found[name] for name in ("agent.turn", "agent.node.router", "agent.node.rag", "rag.ask"))
    assert router.parent.span_id == root.context.span_id and rag.parent.span_id == root.context.span_id
    assert ask.parent.span_id == rag.context.span_id  # nested inside the node's worker thread
    assert len({s.context.trace_id for s in (root, router, rag, ask)}) == 1
    assert router.attributes["agent.route"] == "policy_question"
    assert ask.attributes["rag.answered"] is True and "rag.confidence" in ask.attributes


def test_the_approval_and_the_support_api_calls_are_traced(make_env, spans):
    env = make_env()
    events, _ = turn(env, ALICE, "Refund $100.00 for ORD-1042 because the invoice was wrong")
    approve(env, BOSS, draft_of(events))
    found = spans()
    approval, execute = found["agent.approval"], found["agent.node.action_execute"]
    assert approval.attributes["agent.decision"] == "approve" and approval.attributes["agent.action_type"] == "refund"
    assert execute.parent.span_id == approval.context.span_id
    request_spans = [s for s in found.values() if s.name == "support_api.request"]
    assert request_spans and request_spans[0].attributes["http.response.status_code"] in {200, 201}


def test_prompts_and_answers_stay_out_of_traces_by_default(make_env, spans):
    turn(make_env(), ALICE, QUESTION)
    for span in spans().values():
        assert QUESTION not in json.dumps({k: str(v) for k, v in span.attributes.items()})


def test_content_is_recorded_only_when_explicitly_enabled(make_env):
    exporter = InMemorySpanExporter()
    tracing.activate(tracing.build_tracing(Settings(_env_file=None, trace_include_content=True), exporter=exporter))
    try:
        turn(make_env(), ALICE, QUESTION)
        by_name = {s.name: s for s in exporter.get_finished_spans()}
        assert by_name["agent.turn"].attributes["agent.message"] == QUESTION
        assert by_name["rag.ask"].attributes["rag.question"] == QUESTION
    finally:
        tracing.deactivate()


def test_model_calls_record_token_usage_without_content(spans):
    message = anthropic_message(json.dumps({"answerable": True, "answer": "x [S1]", "citations": ["S1"]}))
    message["usage"] = {"input_tokens": 12, "output_tokens": 7}
    llm = AnthropicLLM(
        "k", "claude-sonnet-5-5", http_client=client(lambda r: http.Response(200, json=message)), max_retries=0
    )
    llm.complete_json("system", "SECRET USER TEXT", ANSWER_SCHEMA)
    call = spans()["llm.call"]
    assert call.attributes["gen_ai.usage.input_tokens"] == 12 and call.attributes["gen_ai.usage.output_tokens"] == 7
    assert call.attributes["gen_ai.request.model"] == "claude-sonnet-5-5"
    assert "SECRET USER TEXT" not in json.dumps({k: str(v) for k, v in call.attributes.items()})


def test_tracing_off_costs_nothing_and_breaks_nothing(make_env):
    tracing.deactivate()
    events, _ = turn(make_env(), ALICE, QUESTION)
    assert events[-1].status == "completed" and events[-1].trace_id is None


def test_log_lines_carry_the_trace_id(spans):
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello", None, None)
    with tracing.span("outer"):
        payload = json.loads(JsonFormatter().format(record))
    assert len(payload["trace_id"]) == 32
    assert "trace_id" not in json.loads(JsonFormatter().format(record))  # outside any span


def test_the_otlp_exporter_is_configured_from_settings():
    configured = tracing.build_tracing(
        Settings(_env_file=None, tracing_exporter="otlp", otel_exporter_otlp_endpoint="http://jaeger:4318/")
    )
    assert configured.enabled
    processor = configured.provider._active_span_processor._span_processors[0]
    assert processor.span_exporter._endpoint == "http://jaeger:4318/v1/traces"
    configured.shutdown()


def test_langsmith_settings_are_exported_for_the_library(monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    tracing.build_tracing(
        Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key="ls-key", langsmith_project="client-a")
    )
    import os

    assert os.environ["LANGSMITH_TRACING"] == "true" and os.environ["LANGSMITH_PROJECT"] == "client-a"
    assert os.environ["LANGSMITH_API_KEY"] == "ls-key"
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.delenv(name, raising=False)
