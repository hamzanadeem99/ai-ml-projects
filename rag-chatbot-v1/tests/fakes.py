"""Test doubles: a scripted LLM, a fixed-confidence reranker and a counting embedder."""

from __future__ import annotations

from typing import Any

from enterprise_rag.embeddings import HashEmbedder


class FakeLLM:
    """Scripted stand-in for the model. Records every call."""

    def __init__(self, json_response: Any = None, text_response: Any = "rewritten query"):
        self.json_response = json_response  # dict | Exception | callable(system, user)
        self.text_response = text_response  # str | Exception
        self.json_calls: list[tuple[str, str]] = []
        self.text_calls: list[tuple[str, str]] = []

    def complete_json(self, system, user, schema, max_tokens=None):
        self.json_calls.append((system, user))
        response = self.json_response(system, user) if callable(self.json_response) else self.json_response
        if isinstance(response, Exception):
            raise response
        return response

    def complete_text(self, system, user, max_tokens=200):
        self.text_calls.append((system, user))
        if isinstance(self.text_response, Exception):
            raise self.text_response
        return self.text_response


class ScoreReranker:
    """Gives every candidate the same confidence so the abstain gate can be tested exactly."""

    name = "fixed"

    def __init__(self, confidence: float):
        self.confidence = confidence

    def rerank(self, query, hits, top_n):
        for hit in hits:
            hit.rerank_score = 0.0
            hit.confidence = self.confidence
        return hits[:top_n]


class CountingEmbedder(HashEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return super().embed_documents(texts)


def cited(answer: str = "Answer text [S1].", ids: tuple[str, ...] = ("S1",)) -> dict:
    return {"answerable": True, "answer": answer, "citations": list(ids)}


def _fill(schema: dict, defs: dict) -> Any:
    """Build a minimal value that satisfies a JSON schema (enough to drive Ragas offline)."""
    if "$ref" in schema:
        return _fill(defs[schema["$ref"].split("/")[-1]], defs)
    if "anyOf" in schema:
        return _fill(next(s for s in schema["anyOf"] if s.get("type") != "null"), defs)
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        return {key: _fill(value, defs) for key, value in schema.get("properties", {}).items()}
    if kind == "array":
        return [_fill(schema.get("items", {}), defs)]
    return {"string": "text", "integer": 1, "number": 0.5, "boolean": True}.get(kind)


def make_fake_judge(fail_on: str | None = None):
    """A Ragas judge that returns schema-valid output without any network call.

    ``fail_on`` names a Ragas response model (for example ``ContextRecallOutput``) that should raise.
    """
    from ragas.llms.base import InstructorBaseRagasLLM

    class FakeJudge(InstructorBaseRagasLLM):
        def __init__(self):
            self.calls: list[str] = []

        def _answer(self, response_model):
            self.calls.append(response_model.__name__)
            if response_model.__name__ == fail_on:
                raise RuntimeError("judge unavailable")
            schema = response_model.model_json_schema()
            return response_model.model_validate(_fill(schema, schema.get("$defs", {})))

        def generate(self, prompt, response_model):
            return self._answer(response_model)

        async def agenerate(self, prompt, response_model):
            return self._answer(response_model)

    return FakeJudge()
