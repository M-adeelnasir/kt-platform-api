"""Idempotent document upserts, current chunk publication, and durable retired-vector cleanup."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy.orm import Session

from ai.chunking import chunk_text
from ai.context import embedding_text
from ai.embedding_cache import EmbeddingScope
from ai.providers import document_service, get_document_cache, get_embedder
from ai.telemetry import count, stage, traced
from config import get_settings
from data.models import Workspace
from data.repositories import (
    ChunkRepository,
    DocumentRepository,
    KnowledgeBaseRepository,
    SourceRepository,
    WorkspaceRepository,
)
from data.vector_cleanup import VectorCleanupRepository
from vector import VectorRecord, get_vector_store


@dataclass(frozen=True)
class IngestResult:
    document_id: uuid.UUID
    chunk_count: int
    outcome: Literal[
        "created", "updated", "metadata_updated", "unchanged", "deleted", "missing"
    ] = "created"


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
    author: str | None = None,
) -> IngestResult:
    """Ingest one text document. Caller owns the transaction (commits after)."""
    workspace_id = workspace.id
    namespace = workspace.pinecone_namespace
    if not external_id or len(external_id) > 512:
        raise ValueError("a bounded external document ID is required")

    with stage("source_scope"):
        source = SourceRepository(session, workspace_id).get(source_id, lock=True)
        if source is None or source.knowledge_base_id != knowledge_base_id:
            raise ValueError("ingest source not found in workspace/KB")
        if source.type == "repository_snapshot":
            raise ValueError("repository sources require versioned snapshot publication")
    repo = DocumentRepository(session, workspace_id)
    existing = repo.get_by_external(source_id, external_id)
    chunks_repo = ChunkRepository(session, workspace_id)
    old_chunks = list(chunks_repo.for_document(knowledge_base_id, existing.id)) if existing else []
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    unchanged_text = existing is not None and existing.deleted_at is None and existing.text == text
    metadata_changed = existing is not None and (existing.title, existing.url, existing.author) != (
        title,
        url,
        author,
    )
    embed_titles = get_settings().embed_titles_enabled
    title_vectors_stale = embed_titles and existing is not None and existing.title != title
    if unchanged_text and existing is not None and not title_vectors_stale:
        existing.fetched_at = datetime.now(UTC)
        if metadata_changed:
            existing.title, existing.url, existing.author = title, url, author
            KnowledgeBaseRepository(session, workspace_id).touch_content(knowledge_base_id)
        session.flush()
        return IngestResult(
            existing.id, len(old_chunks), "metadata_updated" if metadata_changed else "unchanged"
        )
    with stage("chunking"):
        pieces = chunk_text(text)
    with stage("document_write"):
        doc = existing or repo.create(
            source_id=source_id,
            external_id=external_id,
            text=text,
            title=title,
            url=url,
            document_id=uuid.uuid5(source_id, "document:" + external_id),
            author=author,
        )
        doc.ingestion_revision += 1
        doc.text, doc.title, doc.url, doc.author = text, title, url, author
        doc.content_sha256, doc.deleted_at, doc.fetched_at = content_hash, None, datetime.now(UTC)
        if get_settings().embed_cache_enabled:
            get_document_cache().invalidate(
                workspace_id, knowledge_base_id=knowledge_base_id, source_id=source_id
            )
    count("chunk_count", len(pieces))
    with stage("embedding"):
        vectors = (
            document_service(get_embedder()).embed_documents(
                [embedding_text(title, p.text) if embed_titles else p.text for p in pieces],
                scope=EmbeddingScope(workspace_id, knowledge_base_id, source_id),
            )
            if pieces
            else []
        )
    with stage("chunk_write"):
        VectorCleanupRepository(session, workspace_id).enqueue(
            knowledge_base_id,
            namespace,
            [c.id for c in old_chunks],
        )
        for old in old_chunks:
            session.delete(old)
        session.flush()
        chunk_repo = chunks_repo
        chunks = [
            chunk_repo.add(
                document_id=doc.id,
                ordinal=p.ordinal,
                text=p.text,
                token_count=p.token_count,
                chunk_id=uuid.uuid5(doc.id, f"revision:{doc.ingestion_revision}:{p.ordinal}"),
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
        if records:
            get_vector_store().upsert(namespace, records)

    now = datetime.now(UTC)
    for chunk in chunks:
        chunk.embedded_at = now
    with stage("db_flush"):
        KnowledgeBaseRepository(session, workspace_id).touch_content(knowledge_base_id)
        session.flush()

    return IngestResult(
        document_id=doc.id, chunk_count=len(chunks), outcome="updated" if existing else "created"
    )


def delete_ingested_document(
    session: Session,
    *,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    source_id: uuid.UUID,
    external_id: str,
) -> IngestResult:
    source = SourceRepository(session, workspace.id).get(source_id, lock=True)
    if (
        source is None
        or source.knowledge_base_id != knowledge_base_id
        or source.type == "repository_snapshot"
    ):
        raise ValueError("deletion source not found in workspace/KB or unsupported source type")
    doc = DocumentRepository(session, workspace.id).get_by_external(source_id, external_id)
    if doc is None or doc.deleted_at is not None:
        return IngestResult(
            doc.id if doc else uuid.uuid5(source_id, "document:" + external_id), 0, "missing"
        )
    chunks = ChunkRepository(session, workspace.id).for_document(knowledge_base_id, doc.id)
    VectorCleanupRepository(session, workspace.id).enqueue(
        knowledge_base_id, workspace.pinecone_namespace, [c.id for c in chunks]
    )
    for chunk in chunks:
        session.delete(chunk)
    doc.text, doc.title, doc.url, doc.author, doc.content_sha256 = "", None, None, None, None
    doc.deleted_at, doc.fetched_at = datetime.now(UTC), datetime.now(UTC)
    doc.ingestion_revision += 1
    KnowledgeBaseRepository(session, workspace.id).touch_content(knowledge_base_id)
    if get_settings().embed_cache_enabled:
        get_document_cache().invalidate(
            workspace.id, knowledge_base_id=knowledge_base_id, source_id=source_id
        )
    session.flush()
    return IngestResult(doc.id, 0, "deleted")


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
