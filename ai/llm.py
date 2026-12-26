"""LLM provider interfaces and local Ollama generation, with optional schema support."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Any, Literal, Protocol, cast, runtime_checkable

import httpx
from ollama import Client, ResponseError

from ai.cancellation import cancellation_active, checkpoint
from ai.types import LLMMessage, LLMResult
from config import get_settings


class LLMProvider(Protocol):
    def generate(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> LLMResult: ...


@runtime_checkable
class StructuredLLMProvider(Protocol):
    def generate_structured(
        self,
        messages: list[LLMMessage],
        *,
        schema: dict[str, Any],
        temperature: float | None = None,
    ) -> LLMResult: ...


class GenerationError(RuntimeError):
    """The model service failed; this is never the same as an abstention."""


def generate_contract(
    provider: LLMProvider,
    messages: list[LLMMessage],
    *,
    schema: dict[str, Any] | None,
    temperature: float | None = None,
) -> LLMResult:
    """Request JSON, constrained to `schema` when supported; callers still parse strictly."""
    try:
        if schema is not None and isinstance(provider, StructuredLLMProvider):
            return provider.generate_structured(messages, schema=schema, temperature=temperature)
        return provider.generate(messages, json_mode=True, temperature=temperature)
    except (httpx.HTTPError, ResponseError, OSError) as exc:
        raise GenerationError("grounded generation service unavailable") from exc


class OllamaLLMProvider:
    def __init__(
        self,
        base_url: str,
        model: str,
        num_ctx: int,
        *,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        if max_output_tokens is not None and not 1 <= max_output_tokens <= 8192:
            raise ValueError("invalid generation output budget")
        if timeout_seconds is not None and not 0 < timeout_seconds <= 600:
            raise ValueError("invalid generation timeout")
        self._client = (
            Client(host=base_url)
            if timeout_seconds is None
            else Client(host=base_url, timeout=timeout_seconds)
        )
        self._model, self._num_ctx = model, num_ctx
        self._max_output_tokens = max_output_tokens

    def _generate(
        self,
        messages: list[LLMMessage],
        *,
        response_format: Literal["json"] | dict[str, Any] | None,
        temperature: float | None,
    ) -> LLMResult:
        options: dict[str, object] = {"num_ctx": self._num_ctx}
        if self._max_output_tokens is not None:
            options["num_predict"] = self._max_output_tokens
        if temperature is not None:
            options["temperature"] = temperature
        payload = [{"role": m.role, "content": m.content} for m in messages]
        if cancellation_active():
            return self._stream(payload, response_format, options)
        response = self._client.chat(
            model=self._model, messages=payload, options=options, format=response_format
        )
        return LLMResult(
            text=response["message"]["content"],
            model=self._model,
            prompt_eval_count=response.get("prompt_eval_count"),
            eval_count=response.get("eval_count"),
        )

    def _stream(
        self,
        messages: list[dict[str, str]],
        response_format: Literal["json"] | dict[str, Any] | None,
        options: dict[str, object],
    ) -> LLMResult:
        """Same result as a plain call. Closing the stream makes Ollama stop generating."""
        checkpoint()
        text: list[str] = []
        last: Any = None
        stream = self._client.chat(
            model=self._model,
            messages=messages,
            options=options,
            format=response_format,
            stream=True,
        )
        with contextlib.closing(cast("Generator[Any, None, None]", stream)) as parts:
            for part in parts:
                checkpoint()
                text.append(part["message"]["content"] or "")
                last = part
        if last is None or not last.get("done"):
            raise GenerationError("grounded generation ended early")
        return LLMResult(
            text="".join(text),
            model=self._model,
            prompt_eval_count=last.get("prompt_eval_count"),
            eval_count=last.get("eval_count"),
        )

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> LLMResult:
        return self._generate(
            messages, response_format="json" if json_mode else None, temperature=temperature
        )

    def generate_structured(
        self,
        messages: list[LLMMessage],
        *,
        schema: dict[str, Any],
        temperature: float | None = None,
    ) -> LLMResult:
        return self._generate(messages, response_format=schema, temperature=temperature)


def build_llm_provider() -> LLMProvider:
    settings = get_settings()
    return OllamaLLMProvider(settings.ollama_base_url, settings.llm_model, settings.llm_num_ctx)
