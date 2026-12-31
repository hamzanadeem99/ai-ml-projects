"""LLM adapters.

Two behaviours matter to the pipeline, and the adapters keep them distinct:

* ``LLMUnavailable``  the provider is down, rate limited, unreachable, or rejected the credentials
                      or model name. Surfaced to the caller (HTTP 503 / a CLI error) instead of
                      pretending the knowledge base had no answer.
* ``LLMOutputError``  the model refused, was cut off, or returned unusable JSON. The pipeline
                      treats this as "no verified answer" and abstains.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from . import tracing
from .config import ConfigError, Settings


class LLMError(RuntimeError):
    pass


class LLMUnavailable(LLMError):
    pass


class LLMOutputError(LLMError):
    pass


class LLM(Protocol):
    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], max_tokens: int | None = None
    ) -> dict[str, Any]: ...

    def complete_text(self, system: str, user: str, max_tokens: int = 200) -> str: ...


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _parse_json(text: str) -> dict[str, Any]:
    try:
        data = json.loads(_FENCE.sub("", text.strip()))
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"model did not return valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMOutputError("model returned JSON that is not an object")
    return data


def _translate(exc: Exception, sdk: Any, provider: str) -> LLMUnavailable | None:
    """Map SDK errors the caller cannot fix per request (outage, rate limit, bad credentials or
    model name) to ``LLMUnavailable`` with an actionable message. Anything else is a bug and
    propagates unchanged."""
    status = getattr(exc, "status_code", None)
    is_status_error = isinstance(exc, sdk.APIStatusError)
    if isinstance(exc, sdk.APIConnectionError) or (is_status_error and (status == 429 or (status or 0) >= 500)):
        return LLMUnavailable(f"{provider} API unavailable: {exc}")
    if is_status_error and status in (401, 403, 404):
        return LLMUnavailable(
            f"{provider} rejected the request (HTTP {status}). Check the API key, the model name and your "
            f"access to that model: {exc}"
        )
    return None


class AnthropicLLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        max_retries: int = 4,
        http_client: Any = None,
    ):
        import anthropic

        self._sdk = anthropic
        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(
            api_key=api_key, timeout=timeout, max_retries=max_retries, http_client=http_client
        )

    def _create(self, **kwargs: Any) -> Any:
        with tracing.span("llm.call", **{"gen_ai.system": "anthropic", "gen_ai.request.model": self.model}) as current:
            try:
                response = self._client.messages.create(model=self.model, **kwargs)
            except Exception as exc:
                translated = _translate(exc, self._sdk, "Anthropic")
                if translated:
                    raise translated from exc
                raise
            tracing.record_usage(current, response)
            return response

    @staticmethod
    def _text(response: Any) -> str:
        return next((b.text for b in response.content if getattr(b, "type", "") == "text"), "")

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], max_tokens: int | None = None
    ) -> dict[str, Any]:
        response = self._create(
            max_tokens=max_tokens or self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        if response.stop_reason in {"refusal", "max_tokens"}:
            raise LLMOutputError(f"generation stopped early: stop_reason={response.stop_reason}")
        return _parse_json(self._text(response))

    def complete_text(self, system: str, user: str, max_tokens: int = 200) -> str:
        response = self._create(max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}])
        return self._text(response).strip()


class OpenAILLM:
    """OpenAI Chat Completions (and compatible gateways) with strict JSON-schema output."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str | None = None,
        temperature: float | None = None,
        timeout: float = 60.0,
        max_retries: int = 4,
        http_client: Any = None,
    ):
        import openai

        self._sdk = openai
        self.model = model
        self.temperature = temperature
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            http_client=http_client,
        )

    def _create(self, **kwargs: Any) -> Any:
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        with tracing.span("llm.call", **{"gen_ai.system": "openai", "gen_ai.request.model": self.model}) as current:
            try:
                response = self._client.chat.completions.create(model=self.model, **kwargs)
            except Exception as exc:
                translated = _translate(exc, self._sdk, "OpenAI")
                if translated:
                    raise translated from exc
                raise
            tracing.record_usage(current, response)
            return response

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], max_tokens: int | None = None
    ) -> dict[str, Any]:
        response = self._create(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "rag_answer", "strict": True, "schema": schema},
            },
        )
        choice = response.choices[0]
        if choice.finish_reason == "length" or getattr(choice.message, "refusal", None):
            raise LLMOutputError(f"generation stopped early: finish_reason={choice.finish_reason}")
        return _parse_json(choice.message.content or "")

    def complete_text(self, system: str, user: str, max_tokens: int = 200) -> str:
        response = self._create(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return (response.choices[0].message.content or "").strip()


def build_llm(settings: Settings, model: str | None = None) -> LLM:
    if settings.llm_provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise ConfigError("LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY")
        return AnthropicLLM(
            settings.anthropic_api_key.get_secret_value(),
            model or settings.anthropic_model,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    if settings.openai_api_key is None or not settings.openai_model:
        raise ConfigError("LLM_PROVIDER=openai requires OPENAI_API_KEY and OPENAI_MODEL")
    return OpenAILLM(
        settings.openai_api_key.get_secret_value(),
        model or settings.openai_model,
        base_url=settings.openai_base_url,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
