"""Record real generation metadata for isolated functional smoke reports."""

from __future__ import annotations

from ai.llm import LLMProvider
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
