"""Record real generation metadata for isolated functional smoke reports."""

from __future__ import annotations

from typing import Any

from ai.llm import LLMProvider, generate_contract
from ai.types import LLMMessage, LLMResult


class RecordingLLM:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider
        self.last: LLMResult | None = None

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> LLMResult:
        self.last = self.provider.generate(messages, json_mode=json_mode, temperature=temperature)
        return self.last

    def generate_structured(
        self,
        messages: list[LLMMessage],
        *,
        schema: dict[str, Any],
        temperature: float | None = None,
    ) -> LLMResult:
        self.last = generate_contract(
            self.provider, messages, schema=schema, temperature=temperature
        )
        return self.last
