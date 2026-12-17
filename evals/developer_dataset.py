"""Frozen source snapshots and span judgments for repository retrieval evaluation.

Loading never reads referenced paths from disk. Quotes and coordinates are
checked against embedded, hashed sources, not a possibly changed checkout.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Literal[
    "lookup", "behavior", "configuration", "architecture", "debugging", "unanswerable"
]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SourceFile(StrictModel):
    path: str
    text: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        path = PurePosixPath(self.path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in self.path
            or ":" in self.path
            or path.as_posix() != self.path
            or not self.path.endswith(".py")
        ):
            raise ValueError("source path must be a canonical repository-relative Python path")
        if sha256(self.text) != self.sha256:
            raise ValueError(f"source hash mismatch: {self.path}")
        return self


class SpanJudgment(StrictModel):
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    quote: str = Field(min_length=1)
    grade: int = Field(ge=0, le=2)
    rationale: str = Field(min_length=1)

    @property
    def evidence_id(self) -> str:
        return f"{self.path}:L{self.start_line}-L{self.end_line}:{sha256(self.quote)}"


class DeveloperQuestion(StrictModel):
    question_id: str = Field(min_length=1)
    group: str = Field(min_length=1)
    split: Literal["dev", "test"]
    category: Category
    question: str = Field(min_length=1)
    answerable: bool
    expected_claims: list[str]
    judgments: list[SpanJudgment]
    unanswerable_reason: str = ""

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if (self.category == "unanswerable") != (not self.answerable):
            raise ValueError("unanswerable category must agree with answerability")
        positive = any(j.grade > 0 for j in self.judgments)
        if self.answerable != positive:
            raise ValueError("answerability must agree with positive evidence judgments")
        if self.answerable:
            if (
                not self.expected_claims
                or not all(claim.strip() for claim in self.expected_claims)
                or self.unanswerable_reason
            ):
                raise ValueError("answerable question needs expected claims and no absence reason")
        elif self.expected_claims or not self.unanswerable_reason.strip():
            raise ValueError("unanswerable question needs a scoped absence reason and no claims")
        identifiers = [j.evidence_id for j in self.judgments]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("duplicate evidence judgments")
        return self


class Passage(StrictModel):
    passage_id: str
    path: str
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    text: str


def snapshot_hash(sources: list[SourceFile]) -> str:
    return sha256(
        json.dumps(
            [s.model_dump() for s in sorted(sources, key=lambda s: s.path)],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


class DeveloperDataset(StrictModel):
    schema_version: Literal[1]
    dataset_id: str
    created_on: str
    parent_git_revision: str | None
    working_tree_dirty: bool
    snapshot_sha256: str
    review_status: Literal["agent_checked_human_review_pending"]
    reviewer: str
    words_per_chunk: int = Field(ge=1)
    overlap_words: int = Field(ge=0)
    sources: list[SourceFile] = Field(min_length=1)
    questions: list[DeveloperQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dataset(self) -> Self:
        sources = {s.path: s for s in self.sources}
        if len(sources) != len(self.sources):
            raise ValueError("duplicate source paths")
        if self.snapshot_sha256 != snapshot_hash(self.sources):
            raise ValueError("snapshot hash mismatch")
        if self.overlap_words >= self.words_per_chunk:
            raise ValueError("chunk overlap must be smaller than the window")
        ids = [q.question_id for q in self.questions]
        texts = [" ".join(q.question.casefold().split()) for q in self.questions]
        if len(ids) != len(set(ids)) or len(texts) != len(set(texts)):
            raise ValueError("duplicate question IDs or normalized question text")
        groups: dict[str, str] = {}
        for question in self.questions:
            if question.group in groups and groups[question.group] != question.split:
                raise ValueError("question group leaks across dev/test splits")
            groups[question.group] = question.split
            for judgment in question.judgments:
                if not judgment.quote.strip():
                    raise ValueError("evidence quote must contain non-whitespace source text")
                source = sources.get(judgment.path)
                if source is None:
                    raise ValueError(f"unknown evidence source: {judgment.path}")
                lines = source.text.splitlines()
                if judgment.end_line < judgment.start_line or judgment.end_line > len(lines):
                    raise ValueError("evidence line range is invalid")
                quote = "\n".join(lines[judgment.start_line - 1 : judgment.end_line])
                if quote != judgment.quote:
                    raise ValueError(f"evidence quote mismatch: {question.question_id}")
        passages = build_passages(self)
        split_positives: dict[str, set[str]] = {"dev": set(), "test": set()}
        for question in self.questions:
            for judgment in question.judgments:
                covered = [p for p in passages if covers(p, judgment, sources[judgment.path])]
                if judgment.grade > 0:
                    if not covered:
                        raise ValueError(
                            f"positive evidence cannot be retrieved: {question.question_id}"
                        )
                    split_positives[question.split].update(p.passage_id for p in covered)
        if split_positives["dev"] & split_positives["test"]:
            raise ValueError("positive source passages leak across dev/test splits")
        return self


def build_passages(dataset: DeveloperDataset) -> list[Passage]:
    """The live word-window policy, with original source offsets retained offline."""
    passages: list[Passage] = []
    for source in dataset.sources:
        words = list(re.finditer(r"\S+", source.text))
        step = dataset.words_per_chunk - dataset.overlap_words
        for start in range(0, len(words), step):
            window = words[start : start + dataset.words_per_chunk]
            lo, hi = window[0].start(), window[-1].end()
            passages.append(
                Passage(
                    passage_id=f"{source.path}@{source.sha256}:C{lo}-{hi}",
                    path=source.path,
                    start_line=source.text.count("\n", 0, lo) + 1,
                    end_line=source.text.count("\n", 0, hi - 1) + 1,
                    start_char=lo,
                    end_char=hi,
                    text=" ".join(w.group() for w in window),
                )
            )
            if start + dataset.words_per_chunk >= len(words):
                break
    return passages


def covers(passage: Passage, judgment: SpanJudgment, source: SourceFile) -> bool:
    if passage.path != judgment.path:
        return False
    lines = source.text.splitlines(keepends=True)
    lo = sum(len(line) for line in lines[: judgment.start_line - 1])
    quote = "".join(lines[judgment.start_line - 1 : judgment.end_line])
    # Ignore surrounding whitespace, not the code inside the annotated span.
    lo += len(quote) - len(quote.lstrip())
    hi = sum(len(line) for line in lines[: judgment.end_line]) - (len(quote) - len(quote.rstrip()))
    return passage.start_char <= lo and passage.end_char >= hi


def passage_judgments(
    question: DeveloperQuestion, passages: list[Passage], sources: list[SourceFile]
) -> dict[str, int]:
    by_path = {s.path: s for s in sources}
    judgments: dict[str, int] = {}
    for passage in passages:
        grades = [j.grade for j in question.judgments if covers(passage, j, by_path[j.path])]
        if grades:
            judgments[passage.passage_id] = max(grades)
    return judgments


def load_dataset(path: Path) -> DeveloperDataset:
    return DeveloperDataset.model_validate_json(path.read_text(encoding="utf-8"))
