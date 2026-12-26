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


VerificationStatus = Literal["supported", "contradicted", "insufficient"]


class SourceFact(BaseModel):
    """A server-derived syntax fact, not a model-authored behavior assertion."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str = Field(pattern=r"^sf_[0-9a-f]{64}$")
    chunk_id: str
    operation: Literal["python_definition", "python_literal_default"]
    symbol: str
    parameter: str | None = None
    text: str
    source: SourceReference


class SymbolSearchResult(BaseModel):
    name: str
    mode: Literal["current_direct_python_syntax"] = "current_direct_python_syntax"
    complete: Literal[False] = False
    candidate_chunks_checked: int
    matches: list[SourceFact]


class EvidenceCheck(BaseModel):
    chunk_id: str
    status: VerificationStatus
    reason: str
    # Model scores are diagnostics, not calibrated probabilities of factual truth.
    entailment: float | None = None
    contradiction: float | None = None
    neutral: float | None = None


class ClaimCheck(BaseModel):
    claim_index: int
    status: VerificationStatus
    evidence: list[EvidenceCheck] = Field(default_factory=list)


class AnswerVerification(BaseModel):
    method: str = "nli-prose-v1"
    status: VerificationStatus
    reason: str
    checks: list[ClaimCheck] = Field(default_factory=list)


class SupportedClaim(BaseModel):
    text: str
    citation_ids: list[str]
    source_fact: SourceFact | None = None


# Why there is no answer. None of these shows that the sources lack the information.
AbstentionReason = Literal["no_context", "model_abstained", "invalid_output", "claims_rejected"]


class GroundedAnswer(BaseModel):
    """The oracle's contract object (plan §7). Always returned by the grounded-answer path."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    claims: list[SupportedClaim] = Field(default_factory=list)
    verification: AnswerVerification | None = None
    query_id: str | None = None
    # Unset on an answer, and on abstentions saved before the reason was recorded.
    abstention_reason: AbstentionReason | None = None
    # What was searched for, when a follow-up was combined with the questions before it.
    searched_question: str | None = None
