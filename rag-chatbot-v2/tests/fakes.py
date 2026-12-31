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


class AgentLLM:
    """A scripted model for the agent tests. It triages, extracts details and answers by reading the prompt,
    so one object can play the router, the extractor and the RAG generator."""

    NOT_ANSWERABLE = {"answerable": False, "answer": "", "citations": []}

    def __init__(self, unavailable_after: int | None = None, bad_router: bool = False):
        self.calls: list[str] = []
        self.unavailable_after = unavailable_after
        self.bad_router = bad_router
        self._count = 0

    def complete_json(self, system, user, schema, max_tokens=None):
        from enterprise_rag.llm import LLMOutputError, LLMUnavailable

        self._count += 1
        if self.unavailable_after is not None and self._count > self.unavailable_after:
            raise LLMUnavailable("model down")
        kind = (
            "route" if system.startswith("You triage") else "extract" if system.startswith("You extract") else "answer"
        )
        self.calls.append(kind)
        if kind == "route" and self.bad_router:
            raise LLMOutputError("not json")
        return getattr(self, f"_{kind}")(user, schema)

    def complete_text(self, system, user, max_tokens=200):
        self.calls.append("rewrite")
        return "rewritten query"

    @staticmethod
    def _route(user, schema):
        latest = user.split("Latest user message:\n")[-1].lower()
        route, action = "policy_question", "none"
        if "refund" in latest:
            route, action = "needs_ticket_escalation", "refund"
        elif "request leave" in latest or "request time off" in latest:
            route, action = "needs_ticket_escalation", "request_leave"
        elif "escalate" in latest:
            route, action = "needs_ticket_escalation", "escalate_ticket"
        elif "status of order" in latest:
            route, action = "needs_ticket_escalation", "order_status"
        elif "status of ticket" in latest:
            route, action = "needs_ticket_escalation", "ticket_status"
        elif any(word in latest for word in ("poem", "weather", "joke")):
            route = "out_of_scope"
        return {"route": route, "action_type": action, "reason": "scripted"}

    @staticmethod
    def _extract(user, schema):
        import re

        text = user.split("Already collected:")[0]
        lowered = text.lower()
        out = dict.fromkeys(schema["properties"], "")

        def find(pattern, flags=re.IGNORECASE):
            match = re.search(pattern, text, flags)
            return match.group(1) if match and match.groups() else (match.group(0) if match else "")

        if "order_id" in out:
            out["order_id"] = find(r"ORD-\d+")
        if "ticket_id" in out:
            out["ticket_id"] = find(r"TCK-\d+")
        if "related_ticket_id" in out:
            out["related_ticket_id"] = find(r"TCK-\d+")
        if "amount" in out:
            out["amount"] = find(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
        if "reason" in out:
            out["reason"] = find(r"because ([^.\n]+)")
        if "days" in out:
            out["days"] = find(r"(\d+)\s+days?")
        if "start_date" in out:
            out["start_date"] = find(r"\d{4}-\d{2}-\d{2}")
        if "team" in out:
            out["team"] = (find(r"\bto (it|hr|finance|support)\b") or find(r"\b(it|hr|finance|support)\s*:")).lower()
        if "summary" in out:
            if "atl-4031" in lowered:
                out["summary"] = "Connector credentials expired (ATL-4031)"
            else:
                out["summary"] = find(r"\b(?:it|hr|finance|support)\s*:\s*([^\n]+)")
        if "priority" in out and "urgent" in lowered:
            out["priority"] = "urgent"
        if "leave_type" in out and "sick" in lowered:
            out["leave_type"] = "sick"
        return out

    @classmethod
    def _answer(cls, user, schema):
        question = user.rsplit("Question:", 1)[-1].lower()
        if "stock options" in question or ("salary" in question and "$105,000" not in user):
            return dict(cls.NOT_ANSWERABLE)
        return {"answerable": True, "answer": "From the documents [S1].", "citations": ["S1"]}
