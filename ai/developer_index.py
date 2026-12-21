"""Serializable immutable token/fact records. Source modules are never imported."""

from __future__ import annotations

from collections import Counter
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.types import SourceFact


class IndexedCode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_id: UUID
    document_id: UUID
    path: str
    terms: dict[str, int]
    length: int = Field(ge=0)
    facts: list[SourceFact] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_terms(self) -> IndexedCode:
        if any(not t or type(n) is not int or n <= 0 for t, n in self.terms.items()):
            raise ValueError("invalid term frequencies")
        if sum(self.terms.values()) != self.length:
            raise ValueError("index length differs from term frequencies")
        return self


class ImportEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    path: str
    module: str
    level: int = Field(ge=0)
    imported: str
    local: str
    shadowed: bool


class DeveloperArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    contract_version: Literal["kt-developer-index-v1"] = "kt-developer-index-v1"
    snapshot_id: UUID
    workspace_id: UUID
    source_id: UUID
    repository_key: str
    commit: str
    records: list[IndexedCode] = Field(max_length=4096)
    unavailable_python_files: list[str] = Field(default_factory=list)
    imports: list[ImportEdge] = Field(default_factory=list, max_length=4096)

    @model_validator(mode="after")
    def unique_records(self) -> DeveloperArtifact:
        if len({r.chunk_id for r in self.records}) != len(self.records):
            raise ValueError("duplicate index chunk IDs")
        return self


def bm25_scores(records: list[IndexedCode], query: str) -> list[tuple[IndexedCode, float]]:
    import math

    from ai.lexical import tokenize

    if not records:
        return []
    average = sum(r.length for r in records) / len(records)
    if not average:
        return []
    query_terms = set(tokenize(query))
    frequencies = Counter(t for r in records for t in query_terms.intersection(r.terms))
    scored = []
    for record in records:
        score = 0.0
        for term in sorted(query_terms.intersection(record.terms)):
            frequency = record.terms[term]
            idf = math.log1p((len(records) - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
            normalization = 1.2 * (0.25 + 0.75 * record.length / average)
            score += idf * frequency * 2.2 / (frequency + normalization)
        if score > 0:
            scored.append((record, score))
    return sorted(scored, key=lambda pair: (-pair[1], str(pair[0].chunk_id)))
