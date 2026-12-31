"""Shared helpers for the agent tests: a fully wired agent with a scripted model and the demo support backend."""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from enterprise_rag.agent.demo_backend import create_support_app
from enterprise_rag.agent.graph import build_graph
from enterprise_rag.agent.nodes import AgentDeps
from enterprise_rag.agent.schemas import ApproveRequest
from enterprise_rag.agent.service import AgentService
from enterprise_rag.agent.store import AuditStore
from enterprise_rag.agent.support_client import SupportApiClient
from enterprise_rag.agent.tools import build_tools
from enterprise_rag.auth import Principal
from enterprise_rag.pipeline import RAGPipeline
from enterprise_rag.rerank import NoopReranker
from tests.fakes import AgentLLM

NOW = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)
ALICE = Principal("alice", ("all",), "key:alice")
BOB = Principal("bob", ("all",), "key:bob")
BOSS = Principal("boss", ("all", "approver"), "key:boss")


@dataclass
class Env:
    service: AgentService
    store: AuditStore
    support: SupportApiClient
    llm: AgentLLM
    settings: object
    pipeline: RAGPipeline


def build_env(settings, index, embedder, llm: AgentLLM | None = None, **overrides) -> Env:
    config = settings.model_copy(update=overrides)
    llm = llm or AgentLLM()
    pipeline = RAGPipeline(config, index, embedder, NoopReranker(), llm)
    store = AuditStore(":memory:")
    support = SupportApiClient("http://testserver", http_client=TestClient(create_support_app()), sleep=lambda s: None)
    ids = itertools.count(1)
    deps = AgentDeps(
        settings=config,
        pipeline=pipeline,
        llm=llm,
        router_llm=llm,
        tools=build_tools(support),
        store=store,
        now=lambda: NOW,
        new_id=lambda: f"id{next(ids):08d}",
    )
    service = AgentService(build_graph(deps, InMemorySaver()), store, config)
    return Env(service, store, support, llm, config, pipeline)


def turn(env: Env, who: Principal, message: str, thread_id: str | None = None):
    async def go():
        return [event async for event in env.service.stream_turn(who, message, thread_id)]

    events = asyncio.run(go())
    return events, events[-1].thread_id


def kinds(events):
    return [event.type for event in events]


def approve(env: Env, who: Principal, ticket, decision="approve", comment=""):
    request = ApproveRequest(thread_id=ticket.thread_id, action_id=ticket.id, decision=decision, comment=comment)
    return asyncio.run(env.service.approve(who, request))


def draft_of(events):
    return next(e for e in events if e.type == "approval_required").ticket
