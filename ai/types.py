"""Shared AI types (Pydantic at the boundaries, per plan §3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.code_chunking import WORD_POLICY, ChunkPolicy

Role = Literal["system", "user", "assistant"]


class LLMMessage(BaseModel):
    role: Role
    content: str


class LLMResult(BaseModel):
    """Raw model output plus light metadata. RAG/grounding logic lives ABOVE this."""

    text: str
    model: str
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class SourceReference(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    repository_key: str
    commit: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    blob: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    path: str
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    chunking_policy: ChunkPolicy = WORD_POLICY
    symbol: str | None = None

    @model_validator(mode="after")
    def check_range(self) -> SourceReference:
        if self.end_char <= self.start_char or self.end_line < self.start_line:
            raise ValueError("invalid source range")
        return self


class SourceExcerpt(BaseModel):
    chunk_id: str
    document_id: str
    reference: SourceReference
    text: str
    is_current: bool


class Citation(BaseModel):
    """A reference back to a retrieved chunk that supports the answer."""

    chunk_id: str
    document_id: str
    title: str | None = None
    url: str | None = None
    snippet: str | None = None
    source: SourceReference | None = None


class GroundedAnswer(BaseModel):
    """The oracle's contract object (plan §7). Always returned by the grounded-answer path."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
