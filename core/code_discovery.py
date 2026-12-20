"""Bounded, scoped lookup of positive Python definition evidence; no code execution."""

from __future__ import annotations

import re
import uuid

from sqlalchemy.orm import Session

from ai.retrieval import RetrievalCapacityError
from ai.telemetry import count, traced
from ai.types import SymbolSearchResult
from core.provenance import verified_sources
from core.repository_snapshot import valid_path
from core.source_facts import source_fact_catalogues
from data.repositories import ChunkRepository

SYMBOL_PATTERN = r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*"


@traced("find_symbol")
def find_symbol(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    name: str,
    path: str | None = None,
    source_id: uuid.UUID | None = None,
) -> SymbolSearchResult:
    if len(name) > 128 or re.fullmatch(SYMBOL_PATTERN, name) is None:
        raise ValueError("use an exact ASCII Python qualified name")
    if path is not None and (not valid_path(path) or not path.lower().endswith(".py")):
        raise ValueError("use an exact relative Python source path")
    candidates = ChunkRepository(session, workspace_id).symbol_candidates(
        knowledge_base_id,
        name=name,
        path=path,
        source_id=source_id,
        limit=33,
    )
    if len(candidates) > 32:
        raise RetrievalCapacityError("symbol candidate budget exceeded; narrow path or source")
    count("candidate_chunks", len(candidates))
    refs = verified_sources(
        session,
        workspace_id=workspace_id,
        knowledge_base_id=knowledge_base_id,
        chunk_ids=[c.id for c in candidates],
    )
    catalogues = source_fact_catalogues(
        session,
        workspace_id=workspace_id,
        knowledge_base_id=knowledge_base_id,
        sources=refs,
        symbol=name,
        definitions_only=True,
    )
    seen = set()
    matches = []
    for candidate in candidates:
        for fact in catalogues.get(candidate.id, ()):
            ref = fact.source
            identity = (ref.repository_key, ref.commit, ref.path, ref.start_char, ref.end_char)
            if identity not in seen:
                seen.add(identity)
                matches.append(fact)
    count("matches", len(matches))
    result = SymbolSearchResult(
        name=name, candidate_chunks_checked=len(candidates), matches=matches
    )
    if len(result.model_dump_json().encode("utf-8")) > 65536:
        raise RetrievalCapacityError("symbol response budget exceeded; narrow path or source")
    return result
