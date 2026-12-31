"""Prometheus metrics, exposed at ``/metrics`` when ``ENABLE_METRICS=true``.

These turn the monitoring checklist into numbers a dashboard can chart and alert on: how many
questions were answered or refused (and why), how confident retrieval was, where the time goes, and
how fresh the index is. Each app instance owns its own registry, so tests and multiple apps in one
process never collide.
"""

from __future__ import annotations

from datetime import datetime

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .index import IndexMeta
from .schemas import Answer


class Metrics:
    content_type = CONTENT_TYPE_LATEST

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "rag_requests_total", "Chat answers by outcome and abstain reason", ["outcome", "reason"], registry=r
        )
        self.confidence = Histogram(
            "rag_best_chunk_confidence",
            "Reranker confidence of the best retrieved chunk",
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99),
            registry=r,
        )
        self.stage_seconds = Histogram("rag_stage_seconds", "Pipeline stage latency", ["stage"], registry=r)
        self.http_requests = Counter(
            "rag_http_requests_total", "HTTP requests", ["method", "route", "status"], registry=r
        )
        self.http_seconds = Histogram("rag_http_request_seconds", "HTTP request latency", ["route"], registry=r)
        self.rate_limited = Counter("rag_rate_limited_total", "Requests rejected by the rate limiter", registry=r)
        self.llm_unavailable = Counter(
            "rag_llm_unavailable_total", "Requests that failed because the model provider was unavailable", registry=r
        )
        self.feedback = Counter("rag_feedback_total", "User feedback", ["rating"], registry=r)
        self.agent_events = Counter("rag_agent_events_total", "Agent stream events by type", ["type"], registry=r)
        self.agent_decisions = Counter(
            "rag_agent_decisions_total", "Human decisions on drafted actions", ["decision", "status"], registry=r
        )
        self.index_chunks = Gauge("rag_index_chunks", "Chunks in the loaded index", registry=r)
        self.index_created = Gauge(
            "rag_index_created_timestamp_seconds", "Unix time at which the loaded index was built", registry=r
        )

    def observe_answer(self, answer: Answer) -> None:
        outcome = "answered" if answer.answered else "refused"
        self.requests.labels(outcome=outcome, reason=answer.abstain_reason or "none").inc()
        self.confidence.observe(answer.confidence)
        for key, millis in answer.debug.get("timings", {}).items():
            if key.endswith("_ms") and key != "total_ms":
                self.stage_seconds.labels(stage=key[: -len("_ms")]).observe(millis / 1000)

    def observe_http(self, method: str, route: str, status: int, seconds: float) -> None:
        self.http_requests.labels(method=method, route=route, status=str(status)).inc()
        self.http_seconds.labels(route=route).observe(seconds)

    def agent_event(self, event_type: str) -> None:
        self.agent_events.labels(type=event_type).inc()

    def agent_decision(self, decision: str, status: str) -> None:
        self.agent_decisions.labels(decision=decision, status=status).inc()

    def record_index(self, meta: IndexMeta) -> None:
        self.index_chunks.set(meta.n_chunks)
        self.index_created.set(datetime.fromisoformat(meta.created_at).timestamp())

    def render(self) -> bytes:
        return generate_latest(self.registry)
