from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
import json
from typing import Protocol

import httpx

from app.config import Settings
from app.generation.pricing import approximate_tokens
from app.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class StreamEvent:
    """Normalized streaming delta or terminal usage summary from an LLM provider."""

    delta: str = ""
    done: bool = False
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider(Protocol):
    """Provider-agnostic interface for chat completion and SSE streaming."""

    model_name: str

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[StreamEvent]: ...

    async def complete_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamEvent: ...


class StubLLMProvider:
    """Deterministic offline provider for CI, unit tests, and local smoke checks."""

    def __init__(self, model_name: str = "stub/deterministic-v1") -> None:
        self.model_name = model_name

    def _build_reply(self, messages: list[dict[str, str]]) -> str:
        user_msg = messages[-1]["content"] if messages else ""
        # Extract the first chunk ID inside <source id="..."> if present
        import re

        match = re.search(r'<source id="([^"]+)"', user_msg)
        if match:
            cid = match.group(1)
            return f"Based on the retrieved document evidence [{cid}], this answers your query."
        return (
            "I cannot answer this question based on the provided documents. "
            "The retrieved context does not contain sufficient evidence."
        )

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        reply = self._build_reply(messages)
        for token in reply.split(" "):
            yield StreamEvent(delta=token + " ", model=self.model_name)
        in_tok = approximate_tokens(" ".join(m["content"] for m in messages))
        out_tok = approximate_tokens(reply)
        yield StreamEvent(
            done=True,
            model=self.model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    async def complete_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamEvent:
        reply = self._build_reply(messages)
        in_tok = approximate_tokens(" ".join(m["content"] for m in messages))
        out_tok = approximate_tokens(reply)
        return StreamEvent(
            delta=reply,
            done=True,
            model=self.model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )


class OpenRouterProvider:
    """OpenRouter chat completion & SSE streaming provider with retries and fallback."""

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.openrouter_api_key
        self._base_url = settings.openrouter_base_url.rstrip("/")
        self.model_name = settings.openrouter_model
        self._fallback_model = settings.openrouter_fallback_model
        self._timeout = settings.openrouter_timeout_seconds
        self._max_retries = settings.openrouter_max_retries
        self._site_url = settings.openrouter_site_url
        self._app_name = settings.openrouter_app_name
        self._default_max_tokens = settings.llm_max_output_tokens
        self._default_temperature = settings.llm_temperature

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self._site_url,
            "X-Title": self._app_name,
        }

    def _payload(
        self,
        model: str,
        messages: list[dict[str, str]],
        stream: bool,
        max_tokens: int | None,
        temperature: float | None,
    ) -> dict[str, object]:
        return {
            "model": model,
            "messages": messages,
            "stream": stream,
            "max_tokens": max_tokens or self._default_max_tokens,
            "temperature": (
                self._default_temperature if temperature is None else temperature
            ),
        }

    def _candidate_models(self) -> list[str]:
        models = [self.model_name]
        if self._fallback_model and self._fallback_model != self.model_name:
            models.append(self._fallback_model)
        return models

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if not self._api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured.")

        url = f"{self._base_url}/chat/completions"
        last_error: Exception | None = None

        for model in self._candidate_models():
            for attempt in range(self._max_retries + 1):
                emitted_any = False
                collected_parts: list[str] = []
                input_tokens = 0
                output_tokens = 0
                try:
                    async with httpx.AsyncClient(timeout=self._timeout) as client:
                        async with client.stream(
                            "POST",
                            url,
                            headers=self._headers(),
                            json=self._payload(
                                model=model,
                                messages=messages,
                                stream=True,
                                max_tokens=max_tokens,
                                temperature=temperature,
                            ),
                        ) as response:
                            response.raise_for_status()
                            async for line in response.aiter_lines():
                                if not line or not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                chunk = json.loads(data_str)
                                usage = chunk.get("usage")
                                if isinstance(usage, dict):
                                    input_tokens = int(usage.get("prompt_tokens", input_tokens))
                                    output_tokens = int(
                                        usage.get("completion_tokens", output_tokens)
                                    )
                                choices = chunk.get("choices") or []
                                if choices:
                                    delta_text = (
                                        choices[0].get("delta", {}).get("content") or ""
                                    )
                                    if delta_text:
                                        emitted_any = True
                                        collected_parts.append(delta_text)
                                        yield StreamEvent(delta=delta_text, model=model)

                    if input_tokens == 0:
                        input_tokens = approximate_tokens(
                            " ".join(m["content"] for m in messages)
                        )
                    if output_tokens == 0:
                        output_tokens = approximate_tokens("".join(collected_parts))

                    yield StreamEvent(
                        done=True,
                        model=model,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )
                    return
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "openrouter_stream_failed",
                        model=model,
                        attempt=attempt + 1,
                        emitted_any=emitted_any,
                        error=str(exc),
                    )
                    if emitted_any:
                        # Avoid duplicating partial text on retry after bytes were sent.
                        raise
                    if attempt < self._max_retries:
                        await asyncio.sleep(0.5 * (2**attempt))

        assert last_error is not None
        raise last_error

    async def complete_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamEvent:
        if not self._api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured.")

        url = f"{self._base_url}/chat/completions"
        last_error: Exception | None = None

        for model in self._candidate_models():
            for attempt in range(self._max_retries + 1):
                try:
                    async with httpx.AsyncClient(timeout=self._timeout) as client:
                        response = await client.post(
                            url,
                            headers=self._headers(),
                            json=self._payload(
                                model=model,
                                messages=messages,
                                stream=False,
                                max_tokens=max_tokens,
                                temperature=temperature,
                            ),
                        )
                        response.raise_for_status()
                        data = response.json()
                        choices = data.get("choices") or []
                        content = ""
                        if choices:
                            content = choices[0].get("message", {}).get("content") or ""
                        usage = data.get("usage") or {}
                        in_tok = int(
                            usage.get("prompt_tokens")
                            or approximate_tokens(" ".join(m["content"] for m in messages))
                        )
                        out_tok = int(
                            usage.get("completion_tokens") or approximate_tokens(content)
                        )
                        return StreamEvent(
                            delta=content,
                            done=True,
                            model=model,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                        )
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "openrouter_complete_failed",
                        model=model,
                        attempt=attempt + 1,
                        error=str(exc),
                    )
                    if attempt < self._max_retries:
                        await asyncio.sleep(0.5 * (2**attempt))

        assert last_error is not None
        raise last_error


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider."""
    if settings.llm_provider == "stub":
        return StubLLMProvider()
    return OpenRouterProvider(settings)
