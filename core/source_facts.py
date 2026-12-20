"""Attach bounded syntax catalogues only to current, provenance-checked SQL evidence."""

from __future__ import annotations

import uuid
from collections.abc import Mapping

from sqlalchemy.orm import Session

from ai.retrieval import RetrievalCapacityError
from ai.source_facts import (
    MAX_FACTS,
    PythonSourceIndex,
    SourceFactIntegrityError,
    SourceFactsUnavailable,
)
from ai.telemetry import traced
from ai.types import SourceExcerpt, SourceFact
from core.provenance import ProvenanceError
from data.repositories import ChunkRepository


@traced("source_fact_catalogues")
def source_fact_catalogues(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    sources: Mapping[uuid.UUID, SourceExcerpt],
    symbol: str | None = None,
    definitions_only: bool = False,
) -> dict[uuid.UUID, tuple[SourceFact, ...]]:
    if len(sources) > 32:
        raise RetrievalCapacityError("source fact evidence-count budget exceeded")
    rows = ChunkRepository(session, workspace_id).evidence_rows(knowledge_base_id, list(sources))
    indexes: dict[uuid.UUID, PythonSourceIndex | None] = {}
    result = {}
    total = 0
    for chunk, document, snapshot in rows:
        source = sources[chunk.id]
        if (
            snapshot is None
            or not source.is_current
            or not source.reference.path.lower().endswith(".py")
        ):
            continue
        ref = source.reference
        if (
            source.chunk_id != str(chunk.id)
            or source.document_id != str(document.id)
            or ref.repository_key != snapshot.repository_key
            or ref.commit != snapshot.commit_sha
            or ref.path != document.repository_path
            or ref.blob != document.blob_sha
            or ref.content_sha256 != document.content_sha256
            or (ref.start_char, ref.end_char) != (chunk.start_char, chunk.end_char)
        ):
            raise ProvenanceError("source fact reference differs from scoped evidence")
        if document.id not in indexes:
            if len(indexes) >= 8:
                raise RetrievalCapacityError("source fact document-count budget exceeded")
            try:
                indexes[document.id] = PythonSourceIndex(document.text or "")
            except SourceFactsUnavailable:
                indexes[document.id] = None
        index = indexes[document.id]
        if index is None:
            continue
        try:
            facts = index.facts_for(
                str(chunk.id),
                source.reference,
                symbol=symbol,
                definitions_only=definitions_only,
            )
        except SourceFactsUnavailable as exc:
            raise RetrievalCapacityError("source fact catalogue-count budget exceeded") from exc
        except SourceFactIntegrityError as exc:
            raise ProvenanceError("source fact integrity check failed") from exc
        total += len(facts)
        if total > MAX_FACTS:
            raise RetrievalCapacityError("source fact catalogue-count budget exceeded")
        result[chunk.id] = facts
    return result
