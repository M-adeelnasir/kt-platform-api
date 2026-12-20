"""Ingest pipeline (plan §7, §13 step 8): chunk -> embed -> upsert to the vector store +
store chunk text/metadata in Postgres.

The Pinecone vector id == `chunks.id` (plan §7). Vectors are upserted into the workspace
namespace, with `workspace_id`, `knowledge_base_id`, `document_id` in vector metadata so we
can filter inside the namespace later.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from ai.chunking import chunk_text
from ai.embedding_cache import EmbeddingScope
from ai.providers import document_service, get_embedder
from ai.telemetry import count, stage, traced
from data.models import Workspace
from data.repositories import (
    ChunkRepository,
    DocumentRepository,
    SourceRepository,
    WorkspaceRepository,
)
from vector import VectorRecord, get_vector_store


@dataclass(frozen=True)
class IngestResult:
    document_id: uuid.UUID
    chunk_count: int


@traced("ingest_text")
def ingest_text(
    session: Session,
    *,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    source_id: uuid.UUID,
    external_id: str,
    title: str,
    text: str,
    url: str | None = None,
) -> IngestResult:
    """Ingest one text document. Caller owns the transaction (commits after)."""
    workspace_id = workspace.id
    namespace = workspace.pinecone_namespace

    with stage("source_scope"):
        source = SourceRepository(session, workspace_id).get(source_id)
        if source is None or source.knowledge_base_id != knowledge_base_id:
            raise ValueError("ingest source not found in workspace/KB")
    with stage("chunking"):
        pieces = chunk_text(text)
    with stage("document_write"):
        doc = DocumentRepository(session, workspace_id).create(
            source_id=source_id, external_id=external_id, text=text, title=title, url=url
        )
    count("chunk_count", len(pieces))
    if not pieces:
        return IngestResult(document_id=doc.id, chunk_count=0)

    with stage("embedding"):
        vectors = document_service(get_embedder()).embed_documents(
            [p.text for p in pieces],
            scope=EmbeddingScope(workspace_id, knowledge_base_id, source_id),
        )
    with stage("chunk_write"):
        chunk_repo = ChunkRepository(session, workspace_id)
        chunks = [
            chunk_repo.add(
                document_id=doc.id, ordinal=p.ordinal, text=p.text, token_count=p.token_count
            )
            for p in pieces
        ]

    records = [
        VectorRecord(
            id=str(chunk.id),
            values=vec,
            metadata={
                "workspace_id": str(workspace_id),
                "knowledge_base_id": str(knowledge_base_id),
                "document_id": str(doc.id),
            },
        )
        for chunk, vec in zip(chunks, vectors, strict=True)
    ]
    with stage("vector_upsert"):
        get_vector_store().upsert(namespace, records)

    now = datetime.now(UTC)
    for chunk in chunks:
        chunk.embedded_at = now
    with stage("db_flush"):
        session.flush()

    return IngestResult(document_id=doc.id, chunk_count=len(chunks))


def ingest_text_standalone(
    *,
    workspace_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    source_id: uuid.UUID,
    external_id: str,
    title: str,
    text: str,
    url: str | None = None,
) -> IngestResult:
    """Self-contained variant for Celery tasks: opens its own session + transaction."""
    from data.db import session_scope

    with session_scope() as session:
        workspace = WorkspaceRepository(session).get(workspace_id)
        if workspace is None:
            raise ValueError(f"workspace {workspace_id} not found")
        return ingest_text(
            session,
            workspace=workspace,
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            external_id=external_id,
            title=title,
            text=text,
            url=url,
        )
