"""Resolve exact, scoped original evidence, including explicitly requested history."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from pydantic import ValidationError
from sqlalchemy.orm import Session

from ai.chunking import SourceChunk
from ai.code_chunking import AST_POLICY, WORD_POLICY, source_chunks
from ai.telemetry import traced
from ai.types import SourceExcerpt, SourceReference
from core.repository_snapshot import blob_hash, text_hash, valid_path
from data.repositories import ChunkRepository, SourceRepository


class ProvenanceError(RuntimeError):
    """Stored evidence no longer matches its recorded source identity or coordinates."""


@traced("source_provenance")
def verified_sources(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    chunk_ids: Sequence[uuid.UUID],
    current_only: bool = True,
) -> dict[uuid.UUID, SourceExcerpt]:
    rows = ChunkRepository(session, workspace_id).evidence_rows(
        knowledge_base_id,
        chunk_ids,
        current_only=current_only,
    )
    result = {}
    sources = {}
    structures: dict[uuid.UUID, list[SourceChunk]] = {}
    for chunk, document, snapshot in rows:
        if snapshot is None or snapshot.state != "ready":
            continue
        if snapshot.source_id not in sources:
            sources[snapshot.source_id] = SourceRepository(session, workspace_id).get(
                snapshot.source_id
            )
        source = sources[snapshot.source_id]
        try:
            text = document.text
            if (
                text is None
                or document.content_sha256 != text_hash(text)
                or not document.repository_path
                or not valid_path(document.repository_path)
                or snapshot.workspace_id != workspace_id
                or snapshot.source_id != document.source_id
                or source is None
                or source.type != "repository_snapshot"
                or (source.config_json or {}).get("repository_key") != snapshot.repository_key
                or snapshot.id != uuid.uuid5(document.source_id, "snapshot:" + snapshot.commit_sha)
                or document.id != uuid.uuid5(snapshot.id, document.repository_path)
                or not document.blob_sha
                or document.blob_sha != blob_hash(text, object_id_length=len(document.blob_sha))
            ):
                raise ValueError("source identity/hash mismatch")
            if (
                chunk.start_char is None
                or chunk.end_char is None
                or chunk.start_line is None
                or chunk.end_line is None
                or not 0 <= chunk.start_char < chunk.end_char <= len(text)
            ):
                raise ValueError("source offsets missing or outside source")
            original = text[chunk.start_char : chunk.end_char]
            policy = (source.config_json or {}).get("chunking_policy", WORD_POLICY)
            symbol = None
            if policy == AST_POLICY and document.repository_path.casefold().endswith(".py"):
                if document.id not in structures:
                    structures[document.id] = source_chunks(text, document.repository_path, policy)
                pieces = structures[document.id]
                if not 0 <= chunk.ordinal < len(pieces):
                    raise ValueError("AST ordinal outside source")
                piece = pieces[chunk.ordinal]
                if (piece.start_char, piece.end_char, piece.text) != (
                    chunk.start_char,
                    chunk.end_char,
                    chunk.text,
                ):
                    raise ValueError("AST child differs from versioned structure")
                symbol = piece.symbol
                matches_text = original == chunk.text
            else:
                matches_text = (
                    policy in (WORD_POLICY, AST_POLICY) and " ".join(original.split()) == chunk.text
                )
            if (
                not matches_text
                or chunk.id
                != uuid.uuid5(document.id, f"{chunk.ordinal}:{chunk.start_char}:{chunk.end_char}")
                or text.count("\n", 0, chunk.start_char) + 1 != chunk.start_line
                or text.count("\n", 0, chunk.end_char - 1) + 1 != chunk.end_line
            ):
                raise ValueError("source span no longer matches stored child")
            ref = SourceReference(
                repository_key=snapshot.repository_key,
                commit=snapshot.commit_sha,
                blob=document.blob_sha or "",
                path=document.repository_path,
                content_sha256=document.content_sha256,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                chunking_policy=policy,
                symbol=symbol,
            )
        except (ValueError, ValidationError) as exc:
            raise ProvenanceError("stored repository evidence failed integrity checks") from exc
        result[chunk.id] = SourceExcerpt(
            chunk_id=str(chunk.id),
            document_id=str(document.id),
            reference=ref,
            text=original,
            is_current=source.sync_cursor == snapshot.commit_sha,
        )
    return result
