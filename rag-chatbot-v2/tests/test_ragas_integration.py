"""Exercises the real Ragas 0.4 metric classes through our integration code with an offline judge."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("ragas")

from enterprise_rag.config import Settings  # noqa: E402
from enterprise_rag.embeddings import HashEmbedder  # noqa: E402
from enterprise_rag.evaluation.ragas_eval import (  # noqa: E402
    RagasRow,
    build_embeddings_adapter,
    build_judge_llm,
    score_with_ragas,
)
from tests.fakes import make_fake_judge  # noqa: E402

ROW = RagasRow(
    user_input="How many days of annual leave do I get?",
    response="24 days [S1].",
    retrieved_contexts=["Leave Policy > Annual leave\nFull-time employees receive 24 days of paid leave."],
    reference="24 days of paid annual leave.",
)


@pytest.fixture
def offline_settings() -> Settings:
    return Settings(_env_file=None, embedding_provider="hash", reranker_provider="none")


def test_all_four_metrics_are_computed_through_the_real_ragas_classes(offline_settings):
    judge = make_fake_judge()
    [scores] = score_with_ragas([ROW], offline_settings, HashEmbedder(), llm=judge)
    assert set(scores) == {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}
    assert all(isinstance(v, float) for v in scores.values())
    assert {"StatementGeneratorOutput", "ContextRecallOutput", "ContextPrecisionOutput"} <= set(judge.calls)


def test_one_failing_metric_does_not_lose_the_others(offline_settings):
    [scores] = score_with_ragas(
        [ROW], offline_settings, HashEmbedder(), llm=make_fake_judge(fail_on="ContextRecallOutput")
    )
    assert scores["context_recall"] is None
    assert scores["faithfulness"] is not None and scores["context_precision"] is not None


def test_no_rows_means_no_work(offline_settings):
    assert score_with_ragas([], offline_settings, HashEmbedder()) == []


def test_pipeline_embedder_is_exposed_to_ragas():
    adapter = build_embeddings_adapter(HashEmbedder())
    vectors = asyncio.run(adapter.aembed_texts(["alpha", "beta"]))
    assert len(vectors) == 2 and len(vectors[0]) == 512


def test_judge_requires_credentials_for_the_chosen_provider(offline_settings):
    from enterprise_rag.config import ConfigError

    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        build_judge_llm(offline_settings)


# ---- the judge LLM routes, through the real SDKs and the real Ragas adapters -----------------

import json  # noqa: E402

from tests.fakes import _fill  # noqa: E402

try:  # recent SDK releases are built on httpx2; older ones on httpx
    import httpx2 as http  # noqa: E402
except ImportError:  # pragma: no cover
    import httpx as http  # noqa: E402


def _schema_in(text: str) -> dict:
    """Ragas embeds the response schema in the prompt when it asks for JSON."""
    start = text.index("{", text.index("json_schema")) if "json_schema" in text else text.index("{")
    schema, _ = json.JSONDecoder().raw_decode(text[start:])
    return schema


def test_anthropic_judge_route_over_a_mock_http_layer():
    requests: list[dict] = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        system = (
            body["system"] if isinstance(body["system"], str) else " ".join(b.get("text", "") for b in body["system"])
        )
        schema = _schema_in(system)
        message = {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": "x",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [{"type": "text", "text": json.dumps(_fill(schema, schema.get("$defs", {})))}],
        }
        return http.Response(200, json=message)

    settings = Settings(
        _env_file=None,
        anthropic_api_key="sk-fake",
        embedding_provider="hash",
        reranker_provider="none",
        llm_max_retries=0,
    )
    judge = build_judge_llm(settings, http_client=http.AsyncClient(transport=http.MockTransport(handler)))
    [scores] = score_with_ragas([ROW], settings, HashEmbedder(), llm=judge)

    assert all(isinstance(value, float) for value in scores.values())
    assert len(requests) >= 4  # at least one judge call per metric
    assert all(r["model"] == "claude-sonnet-5-5" and r["max_tokens"] == 4096 for r in requests)
    assert not any({"temperature", "top_p", "top_k"} & r.keys() for r in requests)


def test_openai_judge_route_over_a_mock_http_layer():
    def handler(request):
        body = json.loads(request.content)
        if "tools" in body:
            function = body["tools"][0]["function"]
            args = json.dumps(_fill(function["parameters"], function["parameters"].get("$defs", {})))
            message = {
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": function["name"], "arguments": args}}
                ],
            }
        else:
            if body.get("response_format", {}).get("type") == "json_schema":
                schema = body["response_format"]["json_schema"]["schema"]
            else:
                schema = _schema_in(" ".join(m["content"] for m in body["messages"] if isinstance(m["content"], str)))
            message = {"content": json.dumps(_fill(schema, schema.get("$defs", {})))}
        completion = {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
        }
        return http.Response(200, json=completion)

    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_api_key="sk-fake",
        openai_model="judge-model",
        embedding_provider="hash",
        reranker_provider="none",
        llm_max_retries=0,
    )
    judge = build_judge_llm(settings, http_client=http.AsyncClient(transport=http.MockTransport(handler)))
    [scores] = score_with_ragas([ROW], settings, HashEmbedder(), llm=judge)
    assert all(isinstance(value, float) for value in scores.values())
