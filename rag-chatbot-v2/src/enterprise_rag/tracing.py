"""Tracing: OpenTelemetry spans (vendor-neutral) plus optional LangSmith.

OpenTelemetry is the enterprise default because every observability stack (Jaeger, Tempo, Grafana,
Datadog, Honeycomb, Azure Monitor, ...) ingests it. Spans cover the HTTP-facing agent turn, every
graph node, the RAG stages, every model call (with token usage) and every call to the support REST
API. Prompts and answers are NOT attached to spans unless ``TRACE_INCLUDE_CONTENT=true``, because
they can contain personal data.

With tracing off the tracer is a no-op, so the instrumentation costs nothing.

LangGraph runs synchronous nodes in worker threads that do not inherit the caller's OpenTelemetry
context, so the request's W3C ``traceparent`` is carried in the run config and re-attached by
``node_span``.
"""

from __future__ import annotations

import contextlib
import functools
import os
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import NoOpTracer, Span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from . import __version__
from .config import Settings

_propagator = TraceContextTextMapPropagator()
TRACER_NAME = "enterprise_rag"


class Tracing:
    def __init__(self, provider: TracerProvider | None = None, include_content: bool = False):
        self.provider = provider
        self.include_content = include_content
        self._tracer = provider.get_tracer(TRACER_NAME, __version__) if provider else NoOpTracer()

    @property
    def enabled(self) -> bool:
        return self.provider is not None

    def shutdown(self) -> None:
        if self.provider is not None:
            self.provider.shutdown()


_active = Tracing()


def activate(tracing: Tracing) -> None:
    global _active
    _active = tracing


def deactivate() -> None:
    activate(Tracing())


def include_content() -> bool:
    return _active.include_content


@contextlib.contextmanager
def span(name: str, *, context: Any = None, **attributes: Any) -> Iterator[Span]:
    """Start a span that is current for the ``with`` block. Attributes with a None value are skipped."""
    with _active._tracer.start_as_current_span(name, context=context) as current:
        for key, value in attributes.items():
            if value is not None:
                current.set_attribute(key, value)
        yield current


def carrier() -> dict[str, str]:
    """The current span context as W3C headers, safe to store in a run config."""
    headers: dict[str, str] = {}
    _propagator.inject(headers)
    return headers


def current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def node_span(name: str, config: Mapping[str, Any] | None, **attributes: Any):
    """A span for a graph node, parented to the request span carried in the run config."""
    configurable = (config or {}).get("configurable", {}) or {}
    parent = _propagator.extract({k: v for k, v in configurable.items() if isinstance(v, str)})
    return span(
        f"agent.node.{name}",
        context=parent,
        **{"agent.node": name, "agent.thread_id": configurable.get("thread_id"), **attributes},
    )


def traced_node(name: str) -> Callable:
    """Decorator for graph nodes that take ``(state, config)``."""

    def wrap(func: Callable) -> Callable:
        @functools.wraps(func)
        def inner(state: Any, config: RunnableConfig) -> Any:
            with node_span(name, config) as current:
                result = func(state, config)
                if isinstance(result, dict) and result.get("route"):
                    current.set_attribute("agent.route", str(result["route"]))
                return result

        return inner

    return wrap


def record_usage(current: Span, response: Any) -> None:
    """Attach token usage (OpenTelemetry GenAI conventions) from an Anthropic or OpenAI response."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    for attribute, names in (
        ("gen_ai.usage.input_tokens", ("input_tokens", "prompt_tokens")),
        ("gen_ai.usage.output_tokens", ("output_tokens", "completion_tokens")),
    ):
        for name in names:
            value = getattr(usage, name, None)
            if isinstance(value, int):
                current.set_attribute(attribute, value)
                break


def export_langsmith_env(settings: Settings) -> None:
    """LangSmith reads process environment variables, but `.env` values only reach Settings."""
    if not settings.langsmith_tracing:
        return
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    if settings.langsmith_api_key is not None:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint


def build_tracing(settings: Settings, exporter: SpanExporter | None = None) -> Tracing:
    """Create the tracing setup from settings. ``exporter`` can be injected (tests)."""
    export_langsmith_env(settings)
    if exporter is None and settings.tracing_exporter == "none":
        return Tracing(None, settings.trace_include_content)
    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name, "service.version": __version__})
    )
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif settings.tracing_exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        base = settings.otel_exporter_otlp_endpoint
        otlp = OTLPSpanExporter(endpoint=base.rstrip("/") + "/v1/traces") if base else OTLPSpanExporter()
        provider.add_span_processor(BatchSpanProcessor(otlp))
    return Tracing(provider, settings.trace_include_content)
