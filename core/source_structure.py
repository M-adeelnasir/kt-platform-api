"""Request-local reconstruction of versioned AST parent membership from scoped rows."""

from __future__ import annotations

import uuid

from ai.chunking import SourceChunk
from ai.code_chunking import AST_POLICY, WORD_POLICY, source_chunks
from ai.context import PARENT_SIZE, EvidenceChunk
from ai.retrieval import RetrievalCapacityError
from data.models import Chunk
from data.repositories import DocumentRepository, SourceRepository


class SourceStructure:
    def __init__(self, documents: DocumentRepository, sources: SourceRepository) -> None:
        self.documents, self.sources = documents, sources
        self.cache: dict[uuid.UUID, list[SourceChunk] | None] = {}

    def pieces(self, chunk: Chunk) -> list[SourceChunk] | None:
        if chunk.document_id not in self.cache:
            document = self.documents.get(chunk.document_id)
            pieces = None
            if document is not None and document.snapshot_id is not None:
                source = self.sources.get(document.source_id)
                policy = (
                    (source.config_json or {}).get("chunking_policy", WORD_POLICY)
                    if source
                    else WORD_POLICY
                )
                if policy == AST_POLICY and (document.repository_path or "").casefold().endswith(
                    ".py"
                ):
                    try:
                        pieces = source_chunks(
                            document.text or "", document.repository_path or "", policy
                        )
                    except ValueError as exc:
                        raise RetrievalCapacityError("stored AST structure is invalid") from exc
            self.cache[chunk.document_id] = pieces
        return self.cache[chunk.document_id]

    def piece(self, chunk: Chunk) -> SourceChunk | None:
        pieces = self.pieces(chunk)
        if pieces is None:
            return None
        if not 0 <= chunk.ordinal < len(pieces):
            raise RetrievalCapacityError("stored AST child ordinal is invalid")
        piece = pieces[chunk.ordinal]
        if (piece.start_char, piece.end_char, piece.text) != (
            chunk.start_char,
            chunk.end_char,
            chunk.text,
        ):
            raise RetrievalCapacityError("stored child differs from versioned AST structure")
        return piece

    def positions(
        self, anchors: list[Chunk], *, max_parent_children: int
    ) -> list[tuple[uuid.UUID, int]]:
        positions: set[tuple[uuid.UUID, int]] = set()
        for chunk in anchors:
            piece = self.piece(chunk)
            if piece is None:
                start = chunk.ordinal // PARENT_SIZE * PARENT_SIZE
                ordinals = list(range(start, start + PARENT_SIZE))
            else:
                ordinals = [
                    p.ordinal
                    for p in (self.pieces(chunk) or [])
                    if p.parent_key == piece.parent_key
                ]
            if len(ordinals) > max_parent_children:
                raise RetrievalCapacityError("AST parent child-count budget exceeded")
            positions.update((chunk.document_id, ordinal) for ordinal in ordinals)
        return sorted(positions)

    def evidence(self, chunk: Chunk, title: str | None = None) -> EvidenceChunk:
        piece = self.piece(chunk)
        return EvidenceChunk(
            str(chunk.id),
            str(chunk.document_id),
            chunk.ordinal,
            chunk.text,
            title,
            piece.parent_key if piece else None,
            piece.symbol if piece else None,
        )
