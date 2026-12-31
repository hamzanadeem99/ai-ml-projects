"""Client for the REST API of the business systems (orders, tickets, HR, email).

Reads are plain GETs. Every write carries an ``Idempotency-Key`` derived from the thread and the action,
so a retry or a resumed run can never create a second refund or a second ticket. Transient failures
(timeouts, 429, 502-504) are retried with exponential backoff; everything else fails immediately with a
readable message.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx

from .. import tracing

RETRYABLE = {429, 502, 503, 504}


class SupportApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return str(detail) if detail else f"Support API returned HTTP {response.status_code}"


class SupportApiClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        timeout: float = 10.0,
        retries: int = 2,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        headers = {"X-API-Key": api_key} if api_key else {}
        self._http = http_client or httpx.Client(base_url=base_url, timeout=timeout, headers=headers)
        if http_client is not None and api_key:
            http_client.headers["X-API-Key"] = api_key
        self.retries = retries
        self._sleep = sleep

    def _request(
        self, method: str, path: str, *, json: Any = None, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        last: SupportApiError | None = None
        with tracing.span("support_api.request", **{"http.request.method": method, "url.path": path}) as current:
            for attempt in range(self.retries + 1):
                try:
                    response = self._http.request(method, path, json=json, headers=headers)
                except httpx.TransportError as exc:
                    last = SupportApiError(f"The support system is unreachable ({type(exc).__name__}).")
                else:
                    current.set_attribute("http.response.status_code", response.status_code)
                    if response.status_code < 400:
                        return response.json()
                    last = SupportApiError(_detail(response), response.status_code)
                    if response.status_code not in RETRYABLE:
                        raise last
                if attempt < self.retries:
                    self._sleep(0.25 * 2**attempt)
        assert last is not None
        raise last

    # ---- reads -------------------------------------------------------------------------------
    def get_order(self, order_id: str) -> dict[str, Any]:
        return self._request("GET", f"/orders/{order_id}")

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        return self._request("GET", f"/tickets/{ticket_id}")

    # ---- writes (idempotent) -----------------------------------------------------------------
    def create_ticket(self, payload: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        return self._request("POST", "/tickets", json=payload, idempotency_key=idempotency_key)

    def send_email(self, payload: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        return self._request("POST", "/notifications/email", json=payload, idempotency_key=idempotency_key)

    def create_refund(self, payload: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        return self._request("POST", "/refunds", json=payload, idempotency_key=idempotency_key)

    def create_leave_request(self, payload: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        return self._request("POST", "/leave-requests", json=payload, idempotency_key=idempotency_key)
