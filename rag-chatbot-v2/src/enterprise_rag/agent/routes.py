"""HTTP routes of the support agent.

``POST /chat/stream``     run one chat turn, streamed as Server-Sent Events (typed ``StreamEvent`` objects)
``POST /actions/approve`` approve or reject a drafted action; resumes the paused workflow
``GET  /threads/{id}``    restore a conversation (the agent's memory) after a page reload
``GET  /tickets``         the caller's requests, or every request waiting for approval (approvers)
``GET  /tickets/{id}``    one request with its full audit trail
``GET  /me``              who the caller is and whether they can approve
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, TypeAdapter

from ..auth import Principal, is_approver
from ..config import Settings
from ..metrics import Metrics
from ..ratelimit import RateLimiter
from .schemas import (
    ID_PATTERN,
    ApproveRequest,
    ApproveResponse,
    ChatStreamRequest,
    ErrorEvent,
    MeResponse,
    StreamEvent,
    ThreadOut,
    TicketDetail,
    TicketList,
)
from .service import AgentError, AgentService

logger = logging.getLogger(__name__)


def encode(event: BaseModel) -> bytes:
    """One Server-Sent Event: ``event: <type>`` and a JSON ``data`` line."""
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n".encode()  # type: ignore[attr-defined]


def register_agent_routes(
    app: FastAPI,
    *,
    settings: Settings,
    authenticate: Callable[..., Principal],
    limiter: RateLimiter,
    metrics: Metrics,
) -> None:
    @app.exception_handler(AgentError)
    async def agent_error(request: Request, exc: AgentError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    def service_of(request: Request) -> AgentService:
        service = getattr(request.app.state, "agent", None)
        if service is None:
            raise HTTPException(status_code=503, detail="The support agent is not available.")
        return service

    @app.get("/me", response_model=MeResponse, tags=["agent"])
    def me(principal: Principal = Depends(authenticate)) -> MeResponse:
        return MeResponse(
            id=principal.id,
            name=principal.name,
            groups=list(principal.groups),
            can_approve=is_approver(principal, settings),
        )

    @app.post("/chat/stream", tags=["agent"], response_class=StreamingResponse)
    async def chat_stream(
        body: ChatStreamRequest, request: Request, principal: Principal = Depends(authenticate)
    ) -> StreamingResponse:
        """Runs one turn of the support workflow and streams typed events (see the ``StreamEvent`` schema)."""
        service = service_of(request)
        allowed, retry_after = limiter.check(principal.id)
        if not allowed:
            wait = max(1, math.ceil(retry_after))
            metrics.rate_limited.inc()
            raise HTTPException(
                429, f"Too many questions. Try again in {wait} seconds.", headers={"Retry-After": str(wait)}
            )
        thread_id = body.thread_id or service.new_thread_id()
        service.check_thread(principal, thread_id)

        async def events():
            try:
                async for event in service.stream_turn(principal, body.message, thread_id):
                    metrics.agent_event(event.type)  # type: ignore[attr-defined]
                    yield encode(event)
            except AgentError as exc:
                yield encode(ErrorEvent(code="internal", message=str(exc)))
            except Exception:  # never leave the browser hanging on a half-open stream
                logger.exception("agent turn failed")
                metrics.agent_event("error")
                yield encode(ErrorEvent(code="internal", message="Something went wrong on our side."))

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "X-Thread-Id": thread_id},
        )

    @app.post("/actions/approve", response_model=ApproveResponse, tags=["agent"])
    async def approve(
        body: ApproveRequest, request: Request, principal: Principal = Depends(authenticate)
    ) -> ApproveResponse:
        result = await service_of(request).approve(principal, body)
        metrics.agent_decision(body.decision, result.status)
        return result

    @app.get("/threads/{thread_id}", response_model=ThreadOut, tags=["agent"])
    async def get_thread(
        request: Request,
        thread_id: Annotated[str, Path(pattern=ID_PATTERN)],
        principal: Principal = Depends(authenticate),
    ) -> ThreadOut:
        return await service_of(request).get_thread(principal, thread_id)

    @app.get("/tickets", response_model=TicketList, tags=["agent"])
    def list_tickets(
        request: Request,
        scope: Annotated[Literal["mine", "pending"], Query()] = "mine",
        principal: Principal = Depends(authenticate),
    ) -> TicketList:
        return service_of(request).list_tickets(principal, scope)

    @app.get("/tickets/{ticket_id}", response_model=TicketDetail, tags=["agent"])
    def get_ticket(
        request: Request,
        ticket_id: Annotated[str, Path(pattern=ID_PATTERN)],
        principal: Principal = Depends(authenticate),
    ) -> TicketDetail:
        return service_of(request).get_ticket(principal, ticket_id)


def customize_openapi(app: FastAPI) -> None:
    """Document the SSE stream: register every event model and the ``StreamEvent`` union in the schema, so
    ``openapi-typescript`` generates the frontend's event types from the same models the server emits."""

    def openapi() -> dict:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
        union = TypeAdapter(StreamEvent).json_schema(mode="serialization", ref_template="#/components/schemas/{model}")
        definitions = union.pop("$defs", {})
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        for name, definition in definitions.items():
            components.setdefault(name, definition)
        components["StreamEvent"] = union
        post = schema.get("paths", {}).get("/chat/stream", {}).get("post")
        if post is not None:
            post["responses"]["200"] = {
                "description": "A stream of Server-Sent Events; each `data:` line is a JSON `StreamEvent`.",
                "content": {"text/event-stream": {"schema": {"$ref": "#/components/schemas/StreamEvent"}}},
            }
        app.openapi_schema = schema
        return schema

    app.openapi = openapi  # type: ignore[method-assign]
