"""The adapters are exercised against the real SDKs with the HTTP layer replaced by a mock."""

from __future__ import annotations

import json

import anthropic
import numpy as np
import pytest

try:  # recent SDK releases are built on httpx2; older ones on httpx
    import httpx2 as http
except ImportError:  # pragma: no cover
    import httpx as http

from enterprise_rag.embeddings import OpenAIEmbedder
from enterprise_rag.llm import AnthropicLLM, LLMOutputError, LLMUnavailable, OpenAILLM, _parse_json
from enterprise_rag.prompts import ANSWER_SCHEMA

ANSWER = {"answerable": True, "answer": "24 days [S1].", "citations": ["S1"]}


def client(handler) -> http.Client:
    return http.Client(transport=http.MockTransport(handler))


def anthropic_message(text: str, stop_reason: str = "end_turn") -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def chat_completion(content, finish: str = "stop", refusal=None) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content, "refusal": refusal},
            }
        ],
    }


# ---- Anthropic -------------------------------------------------------------------------------


def test_anthropic_requests_schema_constrained_json_and_sends_no_sampling_params():
    seen = {}

    def handler(request):
        credential = request.headers.get("x-api-key") or request.headers.get("authorization", "")
        seen.update(path=request.url.path, credential=credential, body=json.loads(request.content))
        return http.Response(200, json=anthropic_message(json.dumps(ANSWER)))

    llm = AnthropicLLM("sk-test", "claude-sonnet-5-5", http_client=client(handler), max_retries=0)
    assert llm.complete_json("system prompt", "user prompt", ANSWER_SCHEMA) == ANSWER

    body = seen["body"]
    assert seen["path"] == "/v1/messages" and "sk-test" in seen["credential"]
    assert body["model"] == "claude-sonnet-5-5" and body["system"] == "system prompt"
    assert body["messages"] == [{"role": "user", "content": "user prompt"}]
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": ANSWER_SCHEMA}
    assert not {"temperature", "top_p", "top_k"} & body.keys()


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_anthropic_incomplete_generations_are_output_errors(stop_reason):
    handler = lambda request: http.Response(200, json=anthropic_message("{}", stop_reason))  # noqa: E731
    llm = AnthropicLLM("k", "m", http_client=client(handler), max_retries=0)
    with pytest.raises(LLMOutputError):
        llm.complete_json("s", "u", ANSWER_SCHEMA)


@pytest.mark.parametrize("status", [429, 500, 503])
def test_anthropic_outages_become_llm_unavailable(status):
    error = {"type": "error", "error": {"type": "api_error", "message": "try later"}}
    llm = AnthropicLLM("k", "m", http_client=client(lambda r: http.Response(status, json=error)), max_retries=0)
    with pytest.raises(LLMUnavailable):
        llm.complete_text("s", "u")


@pytest.mark.parametrize("status", [401, 403, 404])
def test_bad_credentials_or_model_names_get_an_actionable_message(status):
    error = {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    llm = AnthropicLLM("k", "m", http_client=client(lambda r: http.Response(status, json=error)), max_retries=0)
    with pytest.raises(LLMUnavailable, match="Check the API key, the model name"):
        llm.complete_text("s", "u")


def test_anthropic_request_errors_are_not_disguised_as_outages():
    error = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad request"}}
    llm = AnthropicLLM("k", "m", http_client=client(lambda r: http.Response(400, json=error)), max_retries=0)
    with pytest.raises(anthropic.BadRequestError):
        llm.complete_text("s", "u")


def test_anthropic_text_completion_returns_stripped_text():
    handler = lambda request: http.Response(200, json=anthropic_message("  carry over leave \n"))  # noqa: E731
    llm = AnthropicLLM("k", "m", http_client=client(handler), max_retries=0)
    assert llm.complete_text("s", "u") == "carry over leave"


# ---- OpenAI-compatible -----------------------------------------------------------------------


def test_openai_uses_strict_json_schema_and_omits_temperature_by_default():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return http.Response(200, json=chat_completion(json.dumps(ANSWER)))

    llm = OpenAILLM("sk", "some-model", http_client=client(handler), max_retries=0)
    assert llm.complete_json("sys", "usr", ANSWER_SCHEMA) == ANSWER
    body = seen["body"]
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "temperature" not in body


def test_openai_temperature_is_sent_only_when_configured():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return http.Response(200, json=chat_completion("ok"))

    OpenAILLM("sk", "m", temperature=0.0, http_client=client(handler), max_retries=0).complete_text("s", "u")
    assert seen["body"]["temperature"] == 0.0


def test_openai_truncated_or_refused_generations_are_output_errors():
    for payload in (chat_completion("{", finish="length"), chat_completion(None, refusal="no")):
        llm = OpenAILLM("k", "m", http_client=client(lambda r, p=payload: http.Response(200, json=p)), max_retries=0)
        with pytest.raises(LLMOutputError):
            llm.complete_json("s", "u", ANSWER_SCHEMA)


def test_openai_rate_limits_become_llm_unavailable():
    error = {"error": {"message": "slow down", "type": "rate_limit_error"}}
    llm = OpenAILLM("k", "m", http_client=client(lambda r: http.Response(429, json=error)), max_retries=0)
    with pytest.raises(LLMUnavailable):
        llm.complete_json("s", "u", ANSWER_SCHEMA)


def test_openai_embedder_batches_normalises_and_keeps_order():
    batches = []

    def handler(request):
        inputs = json.loads(request.content)["input"]
        batches.append(inputs)
        data = [
            {"object": "embedding", "index": i, "embedding": [3.0, 4.0] if text == "a" else [0.0, 2.0]}
            for i, text in enumerate(inputs)
        ]
        body = {"object": "list", "data": data[::-1], "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1}}
        return http.Response(200, json=body)

    embedder = OpenAIEmbedder("sk", "m", batch_size=2, http_client=client(handler), max_retries=0)
    vectors = embedder.embed_documents(["a", "b", "a"])
    assert batches == [["a", "b"], ["a"]]
    assert np.allclose(vectors, [[0.6, 0.8], [0.0, 1.0], [0.6, 0.8]])


# ---- JSON parsing ----------------------------------------------------------------------------


def test_parse_json_accepts_fenced_json_and_rejects_everything_else():
    assert _parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    for bad in ("not json", "[1, 2]", ""):
        with pytest.raises(LLMOutputError):
            _parse_json(bad)
