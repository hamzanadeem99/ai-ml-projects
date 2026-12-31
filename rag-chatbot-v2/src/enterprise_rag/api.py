"""HTTP API and the built-in chat page.

``GET  /``             the chat page (white-label: name, colour and welcome text come from settings)
``POST /v1/chat``      ask a question, optionally with conversation history
``POST /v1/feedback``  thumbs up or down on an answer
``GET  /healthz``      liveness and index information
``GET  /metrics``      Prometheus metrics, only when ENABLE_METRICS=true

Authentication: send ``X-API-Key``. Each key maps to the access groups it may read (see ``API_KEYS``
in the README). Groups come from the server-side key table and are never accepted from the request
body, so a caller cannot grant itself access to restricted documents. In production, replace the key
table with your identity provider (OIDC/JWT) and derive groups from its claims.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import secrets
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from . import tracing as tracing_module
from .agent.routes import customize_openapi, register_agent_routes
from .agent.service import AgentService, build_agent
from .auth import Principal
from .bootstrap import load_pipeline
from .config import Settings
from .feedback import FeedbackStore
from .llm import LLMUnavailable
from .logging_setup import request_id_var
from .metrics import Metrics
from .pipeline import RAGPipeline
from .ratelimit import RateLimiter
from .schemas import Turn
from .tracing import Tracing, build_tracing

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
MAX_QUESTION_CHARS = 2000


class TurnIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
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


class FeedbackRequest(BaseModel):
    request_id: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=500)
    question: str = Field(default="", max_length=MAX_QUESTION_CHARS)
    answer: str = Field(default="", max_length=4000)


def _authenticator(settings: Settings):
    def authenticate(request: Request, x_api_key: str | None = Header(default=None)) -> Principal:
        if not settings.api_keys:  # development mode, warned about at startup
            host = request.client.host if request.client else "unknown"
            return Principal("anonymous", ("all",), f"ip:{host}")
        supplied = (x_api_key or "").encode("utf-8")
        matched: tuple[str, list[str]] | None = None
        for key, groups in settings.api_keys.items():
            if secrets.compare_digest(key.encode("utf-8"), supplied):
                matched = (key, groups)
        if matched is None:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
        digest = hashlib.sha256(matched[0].encode("utf-8")).hexdigest()[:12]
        return Principal("api-key", tuple(matched[1]), f"key:{digest}")

    return authenticate


def _readable_ink(hex_color: str) -> str:
    """Black or white text, whichever has more contrast on the brand colour (WCAG luminance)."""
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return "#111111" if luminance > 0.179 else "#ffffff"


def create_app(
    pipeline: RAGPipeline | None = None,
    settings: Settings | None = None,
    *,
    clock=time.monotonic,
    agent: AgentService | None = None,
    tracing: Tracing | None = None,
) -> FastAPI:
    settings = settings or Settings()
    tracer = tracing or build_tracing(settings)
    tracing_module.activate(tracer)
    metrics = Metrics()
    limiter = RateLimiter(settings.rate_limit_per_minute, clock=clock)
    feedback = FeedbackStore(settings.feedback_file if settings.feedback_enabled else None)
    authenticate = _authenticator(settings)
    page_policy = (
        "default-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'self'; "
        f"frame-ancestors {settings.csp_frame_ancestors}"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            app.state.pipeline = load_pipeline(settings)
        metrics.record_index(app.state.pipeline.index.meta)
        if not settings.api_keys:
            logger.warning("API_KEYS is empty: the API is running without authentication")
        async with AsyncExitStack() as stack:
            if settings.agent_enabled and app.state.agent is None:
                app.state.agent = await build_agent(settings, app.state.pipeline, stack)
            yield
        tracer.shutdown()  # flush buffered spans

    docs = {} if settings.enable_docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title=settings.app_name, version=__version__, lifespan=lifespan, **docs)
    app.state.pipeline = pipeline
    app.state.agent = agent
    if pipeline is not None:  # lifespan does not run unless the app is started as a context manager
        metrics.record_index(pipeline.index.meta)

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Retry-After"],
            max_age=600,
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        supplied = request.headers.get("x-request-id", "")
        request_id = supplied if _SAFE_REQUEST_ID.match(supplied) else uuid.uuid4().hex
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        route = getattr(request.scope.get("route"), "path", "unmatched")
        metrics.observe_http(request.method, route, response.status_code, time.perf_counter() - started)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith(("/v1/", "/chat/", "/actions/", "/tickets", "/threads/", "/me")):
            response.headers.setdefault("Cache-Control", "no-store")  # streams set their own no-transform
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = page_policy
        return response

    # ---- the chat page ---------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def chat_page() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    @app.get("/ui/config", include_in_schema=False)
    def ui_config() -> dict:
        return {
            "app_name": settings.app_name,
            "welcome_message": settings.welcome_message,
            "requires_key": bool(settings.api_keys),
            "max_question_chars": MAX_QUESTION_CHARS,
            "version": __version__,
        }

    @app.get("/ui/theme.css", include_in_schema=False)
    def ui_theme() -> Response:
        css = f":root {{ --accent: {settings.brand_color}; --accent-ink: {_readable_ink(settings.brand_color)}; }}\n"
        return Response(css, media_type="text/css")

    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

    # ---- API -------------------------------------------------------------------------------
    @app.get("/healthz")
    def healthz(request: Request) -> dict:
        loaded = request.app.state.pipeline
        if loaded is None:
            raise HTTPException(status_code=503, detail="Pipeline not loaded")
        meta = loaded.index.meta
        return {
            "status": "ok",
            "version": __version__,
            "chunks": meta.n_chunks,
            "embedder": meta.embedder,
            "index_created_at": meta.created_at,
        }

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request, principal: Principal = Depends(authenticate)) -> ChatResponse:
        allowed, retry_after = limiter.check(principal.id)
        if not allowed:
            wait = max(1, math.ceil(retry_after))
            metrics.rate_limited.inc()
            raise HTTPException(
                status_code=429,
                detail=f"Too many questions. Try again in {wait} seconds.",
                headers={"Retry-After": str(wait)},
            )
        started = time.perf_counter()
        history = [Turn(t.role, t.content) for t in body.history]
        try:
            answer = request.app.state.pipeline.ask(body.question, history, groups=principal.groups)
        except LLMUnavailable as exc:
            metrics.llm_unavailable.inc()
            logger.error("language model unavailable: %s", exc)
            raise HTTPException(
                status_code=503, detail="The language model is temporarily unavailable. Please retry."
            ) from exc
        metrics.observe_answer(answer)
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

    @app.post("/v1/feedback", status_code=202)
    def post_feedback(body: FeedbackRequest, principal: Principal = Depends(authenticate)) -> dict:
        feedback.record(
            request_id=body.request_id,
            rating=body.rating,
            principal=principal.id,
            comment=body.comment,
            question=body.question if settings.log_questions else None,
            answer=body.answer if settings.log_questions else None,
        )
        metrics.feedback.labels(rating=body.rating).inc()
        return {"status": "recorded"}

    if settings.enable_metrics:

        @app.get("/metrics", include_in_schema=False)
        def prometheus_metrics() -> Response:
            return Response(metrics.render(), media_type=metrics.content_type)

    register_agent_routes(app, settings=settings, authenticate=authenticate, limiter=limiter, metrics=metrics)
    customize_openapi(app)
    return app
