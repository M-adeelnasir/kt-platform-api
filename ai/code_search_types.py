"""Bounded lexical code-search contracts; ranking is neither proof nor probability."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ai.lexical import tokenize
from ai.types import SourceReference


class CodeSearchRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    query: str = Field(min_length=1, max_length=256)
    source_id: uuid.UUID | None = None
    path: str | None = Field(default=None, max_length=384)
    path_prefix: str | None = Field(default=None, max_length=384)
    top_k: int = Field(default=5, ge=1, le=10, strict=True)

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        value = value.strip()
        if (
            not tokenize(value)
            or len(tokenize(value)) > 64
            or any(ord(c) < 32 or ord(c) == 127 for c in value)
        ):
            raise ValueError("use a nonempty identifier/text query with at most 64 lexical tokens")
        return value

    @model_validator(mode="after")
    def check_filters(self) -> CodeSearchRequest:
        if self.path is not None and self.path_prefix is not None:
            raise ValueError("choose an exact path or a directory prefix")
        return self


class CodeSearchHead(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source_id: uuid.UUID
    repository_key: str
    commit: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")


class CodeSearchHit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_id: uuid.UUID
    score: float = Field(gt=0, allow_inf_nan=False)
    text: str
    source: SourceReference
    is_current: Literal[True] = True
    excerpt_truncated: bool

    @model_validator(mode="after")
    def check_span(self) -> CodeSearchHit:
        if (
            not self.text
            or len(self.text.encode("utf-8")) > 4096
            or len(self.text) != self.source.end_char - self.source.start_char
            or self.source.end_line - self.source.start_line != self.text[:-1].count("\n")
        ):
            raise ValueError("code search excerpt differs from its source coordinates or budget")
        return self


class CodeSearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["kt-code-search-v1"] = "kt-code-search-v1"
    mode: Literal["python_bm25"] = "python_bm25"
    complete: Literal[False] = False
    request: CodeSearchRequest
    heads: list[CodeSearchHead] = Field(default_factory=list, max_length=8)
    candidate_chunks_checked: int = Field(ge=0, le=256)
    ranked_matches: int = Field(ge=0, le=256)
    has_more: bool
    matches: list[CodeSearchHit] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def check_results(self) -> CodeSearchResult:
        heads = {h.source_id: h for h in self.heads}
        if (
            len(heads) != len(self.heads)
            or (
                self.request.source_id is not None
                and any(h.source_id != self.request.source_id for h in self.heads)
            )
            or not len(self.matches) <= self.ranked_matches <= self.candidate_chunks_checked
            or len(self.matches) != min(self.request.top_k, self.ranked_matches)
            or self.has_more != (self.ranked_matches > len(self.matches))
            or len({m.chunk_id for m in self.matches}) != len(self.matches)
        ):
            raise ValueError("inconsistent code search result counts")
        for match in self.matches:
            head = heads.get(match.source_id)
            if (
                head is None
                or head.commit != match.source.commit
                or head.repository_key != match.source.repository_key
                or (
                    self.request.source_id is not None and match.source_id != self.request.source_id
                )
                or (self.request.path is not None and match.source.path != self.request.path)
                or (
                    self.request.path_prefix is not None
                    and not match.source.path.startswith(self.request.path_prefix + "/")
                )
            ):
                raise ValueError("code search hit differs from requested source/path scope")
        if any(
            self.matches[i].score < self.matches[i + 1].score for i in range(len(self.matches) - 1)
        ):
            raise ValueError("code search scores are not descending")
        return self
