"""Versioned syntax associations, deliberately distinct from resolved runtime references."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.types import SourceFact, SourceReference

MAX_REFERENCE_FILES = 128
MAX_REFERENCE_MATCHES = 64

ReferenceKind = Literal["import", "load"]
ReferenceReason = Literal[
    "direct_import",
    "import_associated_load",
    "local_name_load",
    "possible_shadowing_or_dynamic_scope",
    "reexport_associated_load",
]


class ReferenceTarget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*$",
    )
    path: str = Field(min_length=1, max_length=384)
    source_id: uuid.UUID
    module_root: str = Field(default="", max_length=384)
    follow_reexports: bool = False
    max_hops: int = Field(default=3, ge=1, le=4, strict=True)


class PythonReference(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: ReferenceKind
    association: Literal["import_syntax", "candidate_only"]
    reason: ReferenceReason
    spelling: str = Field(max_length=1024)
    chunk_id: uuid.UUID
    source: SourceReference
    via_modules: list[str] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def check_span(self) -> PythonReference:
        if (
            self.source.end_char - self.source.start_char != len(self.spelling)
            or self.source.end_line - self.source.start_line != self.spelling.count("\n")
            or (self.kind == "import") != (self.association == "import_syntax")
            or (self.kind == "import") != (self.reason == "direct_import")
        ):
            raise ValueError("reference kind or source span is inconsistent")
        return self


class ReferenceSearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["kt-python-references-v1"] = "kt-python-references-v1"
    target: ReferenceTarget
    definition: SourceFact | None = None
    status: Literal["ok", "target_not_found"]
    complete: Literal[False] = False
    # Parsed in full. Ruled-out files name neither the symbol nor its module, so they cannot
    # hold an association this syntax search recognizes.
    files_checked: int = Field(default=0, ge=0, le=MAX_REFERENCE_FILES)
    files_ruled_out: int = Field(default=0, ge=0)
    skipped_files: list[str] = Field(default_factory=list, max_length=MAX_REFERENCE_FILES)
    uncovered_spans: int = Field(default=0, ge=0)
    # Set only when nothing matched: folders from which some file does import this module.
    suggested_module_roots: list[str] = Field(default_factory=list, max_length=8)
    # Covered matches found in checked files. More than len(matches) means the list was cut.
    matches_found: int = Field(default=0, ge=0)
    matches: list[PythonReference] = Field(default_factory=list, max_length=MAX_REFERENCE_MATCHES)

    @model_validator(mode="after")
    def check_definition(self) -> ReferenceSearchResult:
        if (self.status == "ok") != (self.definition is not None):
            raise ValueError("reference result status requires a matching definition")
        if self.definition is None and (self.matches or self.files_checked or self.skipped_files):
            raise ValueError("missing target cannot have reference evidence")
        if self.matches_found < len(self.matches):
            raise ValueError("reference count is smaller than the returned matches")
        return self
