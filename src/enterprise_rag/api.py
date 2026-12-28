"""HTTP API.

``POST /v1/chat``  ask a question (optionally with conversation history).
``GET  /healthz``  liveness and index information.

Authentication: send ``X-API-Key``. Each key maps to the access groups it may read (see
``API_KEYS`` in the README). Groups come from the server-side key table and are never accepted
from the request body, so a caller cannot grant itself access to restricted documents. In
production, replace the key table with your identity provider (OIDC/JWT) and derive groups
from its claims.
"""

from __future__ import annotations

import logging
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from . import __version__
from .bootstrap import load_pipeline
from .config import Settings
from .llm import LLMUnavailable
from .logging_setup import request_id_var
from .pipeline import RAGPipeline
from .schemas import Turn

logger = logging.getLogger(__name__)

_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class TurnIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[TurnIn] = Field(default_factory=list, max_length=20)


class CitationOut(BaseModel):
    id: str
    doc_id: str
    title: str
    section: str
    page: int | None
    snippet: str
    score: float | None


class ChatResponse(BaseModel):
    answer: str
    answered: bool
    abstain_reason: str | None
    citations: list[CitationOut]
    request_id: str
    latency_ms: int


@dataclass(frozen=True)
class Principal:
    name: str
    groups: tuple[str, ...]


def _authenticator(settings: Settings):
    def authenticate(x_api_key: str | None = Header(default=None)) -> Principal:
        if not settings.api_keys:  # development mode, warned about at startup
            return Principal("anonymous", ("all",))
        supplied = (x_api_key or "").encode("utf-8")
        matched: list[str] | None = None
        for key, groups in settings.api_keys.items():
            if secrets.compare_digest(key.encode("utf-8"), supplied):
                matched = groups
        if matched is None:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
        return Principal("api-key", tuple(matched))

    return authenticate


def create_app(pipeline: RAGPipeline | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            app.state.pipeline = load_pipeline(settings)
        if not settings.api_keys:
            logger.warning("API_KEYS is empty: the API is running without authentication")
        yield

    app = FastAPI(title="Enterprise RAG", version=__version__, lifespan=lifespan)
    app.state.pipeline = pipeline
    authenticate = _authenticator(settings)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        supplied = request.headers.get("x-request-id", "")
        request_id = supplied if _SAFE_REQUEST_ID.match(supplied) else uuid.uuid4().hex
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.get("/healthz")
    def healthz(request: Request) -> dict:
        loaded = request.app.state.pipeline
        if loaded is None:
            raise HTTPException(status_code=503, detail="Pipeline not loaded")
        return {"status": "ok", "chunks": loaded.index.meta.n_chunks, "embedder": loaded.index.meta.embedder}

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request, principal: Principal = Depends(authenticate)) -> ChatResponse:
        started = time.perf_counter()
        history = [Turn(t.role, t.content) for t in body.history]
        try:
            answer = request.app.state.pipeline.ask(body.question, history, groups=principal.groups)
        except LLMUnavailable as exc:
            logger.error("language model unavailable: %s", exc)
            raise HTTPException(
                status_code=503, detail="The language model is temporarily unavailable. Please retry."
            ) from exc
        return ChatResponse(
            answer=answer.answer,
            answered=answer.answered,
            abstain_reason=answer.abstain_reason,
            citations=[
                CitationOut(
                    id=c.id,
                    doc_id=c.doc_id,
                    title=c.title,
                    section=c.section,
                    page=c.page,
                    snippet=c.snippet,
                    score=c.score,
                )
                for c in answer.citations
            ],
            request_id=request.state.request_id,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    return app
