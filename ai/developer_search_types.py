"""Paged persistent code-search contract; cursors are bound to scope and source revisions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.code_search_types import CodeSearchHead, CodeSearchHit, CodeSearchRequest
from ai.types import SourceFact


class DeveloperSearchRequest(CodeSearchRequest):
    kind: Literal["text", "symbol"] = "text"
    language: Literal["python", "all"] = "python"
    cursor: str | None = Field(default=None, max_length=1024)


class DeveloperSearchHit(CodeSearchHit):
    definitions: list[SourceFact] = Field(default_factory=list)


class DeveloperSearchPage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["kt-developer-search-v1"] = "kt-developer-search-v1"
    request: DeveloperSearchRequest
    heads: list[CodeSearchHead] = Field(max_length=8)
    content_revision: int = Field(ge=0)
    candidate_chunks_checked: int = Field(ge=0, le=8192)
    ranked_matches: int = Field(ge=0, le=8192)
    offset: int = Field(ge=0, le=8192)
    next_cursor: str | None = None
    complete: Literal[False] = False
    matches: list[DeveloperSearchHit] = Field(max_length=10)
    unavailable_python_files: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent_page(self) -> DeveloperSearchPage:
        heads = {h.source_id: h for h in self.heads}
        if (
            len(heads) != len(self.heads)
            or not self.offset <= self.ranked_matches <= self.candidate_chunks_checked
            or len(self.matches) != min(self.request.top_k, self.ranked_matches - self.offset)
            or (self.next_cursor is not None)
            != (self.offset + len(self.matches) < self.ranked_matches)
            or len({m.chunk_id for m in self.matches}) != len(self.matches)
        ):
            raise ValueError("inconsistent developer page counts")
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
                or (
                    self.request.language == "python"
                    and not match.source.path.lower().endswith(".py")
                )
                or any(
                    f.chunk_id != str(match.chunk_id)
                    or f.source.commit != head.commit
                    or f.source.path != match.source.path
                    for f in match.definitions
                )
            ):
                raise ValueError("developer hit violates requested source/path scope")
        if any(
            self.matches[i].score < self.matches[i + 1].score for i in range(len(self.matches) - 1)
        ):
            raise ValueError("developer page ranking is not descending")
        return self
