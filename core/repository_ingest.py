"""Durable staging, idempotent vector writes, atomic head publication, retired cleanup.

Owns its session commits. Run in a dedicated admin/worker session, not a request's
unrelated transaction. Publication holds a per-source row lock during indexing.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from ai.code_chunking import WORD_POLICY, CodeChunkingError, source_chunks
from ai.context import embedding_text
from ai.document_embeddings import EmbeddingError
from ai.embedder import Embedder
from ai.embedding_cache import EmbeddingScope
from ai.providers import document_service
from ai.telemetry import count, stage, traced
from config import get_settings
from core.developer_index import build_developer_index
from core.repository_snapshot import SnapshotError, SnapshotManifest, text_hash
from data.models import Chunk, Document, RepositorySnapshot, Workspace
from data.repositories import KnowledgeBaseRepository
from data.snapshots import SnapshotRepository
from vector.client import VectorRecord, VectorStore
from vector.snapshots import snapshot_namespace


@dataclass(frozen=True)
class PublicationResult:
    source_id: uuid.UUID
    snapshot_id: uuid.UUID
    commit: str
    files: int
    chunks: int
    cleanup_pending: bool


TITLE_PROFILE = ":title-v1"


def _expected_rows(
    manifest: SnapshotManifest,
    *,
    workspace_id: uuid.UUID,
    source_id: uuid.UUID,
) -> tuple[uuid.UUID, list[Document], list[Chunk]]:
    snapshot_id = uuid.uuid5(source_id, "snapshot:" + manifest.commit)
    documents: list[Document] = []
    chunks: list[Chunk] = []
    for file in manifest.files:
        document_id = uuid.uuid5(snapshot_id, file.path)
        documents.append(
            Document(
                id=document_id,
                workspace_id=workspace_id,
                source_id=source_id,
                external_id=f"git:{manifest.commit}:{text_hash(file.path)}",
                title=file.path,
                text=file.text,
                snapshot_id=snapshot_id,
                repository_path=file.path,
                blob_sha=file.blob,
                content_sha256=file.sha256,
            )
        )
        try:
            pieces = source_chunks(file.text, file.path, manifest.policy)
        except CodeChunkingError as exc:
            raise SnapshotError(f"{file.path}: selected chunking policy rejected source") from exc
        for piece in pieces:
            if len(piece.text.encode("utf-8")) > 16384 or len(chunks) >= 4096:
                raise SnapshotError("snapshot child-size/count budget exceeded")
            chunks.append(
                Chunk(
                    id=uuid.uuid5(
                        document_id, f"{piece.ordinal}:{piece.start_char}:{piece.end_char}"
                    ),
                    workspace_id=workspace_id,
                    document_id=document_id,
                    ordinal=piece.ordinal,
                    text=piece.text,
                    token_count=piece.token_count,
                    start_char=piece.start_char,
                    end_char=piece.end_char,
                    start_line=piece.start_line,
                    end_line=piece.end_line,
                )
            )
    return snapshot_id, documents, chunks


def _check_rows(
    actual: list[Document] | list[Chunk],
    expected: list[Document] | list[Chunk],
    fields: tuple[str, ...],
) -> None:
    left, right = {row.id: row for row in actual}, {row.id: row for row in expected}
    if set(left) != set(right) or any(
        getattr(left[key], field) != getattr(right[key], field) for key in left for field in fields
    ):
        raise SnapshotError("staged evidence differs from captured immutable source")


def cleanup_retired(
    session: Session,
    *,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    source_id: uuid.UUID,
    store: VectorStore,
) -> None:
    repo = SnapshotRepository(session, workspace.id)
    source = repo.source(knowledge_base_id, source_id, lock=True)
    if source is None or not source.sync_cursor:
        raise SnapshotError("repository source has no active snapshot")
    after = None
    while ids := repo.retired_snapshot_ids(source_id, source.sync_cursor, after=after):
        for snapshot_id in ids:
            store.delete_namespace(snapshot_namespace(workspace.pinecone_namespace, snapshot_id))
        after = ids[-1]
    session.commit()


@traced("repository_publish")
def publish_snapshot(
    session: Session,
    *,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    source_id: uuid.UUID,
    manifest: SnapshotManifest,
    embedder: Embedder,
    store: VectorStore,
    embedding_profile: str,
    restore: bool = False,
    rebase_staged: bool = False,
    allow_empty: bool = False,
) -> PublicationResult:
    embed_titles = get_settings().embed_titles_enabled
    if embedding_profile and embed_titles:
        # Vectors with and without titles must never share one published source.
        embedding_profile += TITLE_PROFILE
    if not embedding_profile or len(embedding_profile) > 255:
        raise SnapshotError("an explicit immutable embedding profile is required")
    if type(embedder.dim) is not int or embedder.dim < 1:
        raise SnapshotError("invalid embedding dimension")
    # Revalidate nested content even for manifests constructed programmatically.
    manifest = SnapshotManifest.model_validate_json(manifest.model_dump_json())
    with stage("prepare"):
        sid, expected_docs, expected_chunks = _expected_rows(
            manifest,
            workspace_id=workspace.id,
            source_id=source_id,
        )
    count("document_count", len(expected_docs))
    count("chunk_count", len(expected_chunks))
    if not expected_chunks and not allow_empty:
        raise SnapshotError("empty snapshot publication requires allow_empty")
    repo = SnapshotRepository(session, workspace.id)
    try:
        source = repo.source(knowledge_base_id, source_id, lock=True)
        if source is None:
            raise SnapshotError("repository source not found in workspace/KB")
        config = source.config_json or {}
        previous_policy = config.get(
            "chunking_policy", WORD_POLICY if "embedding_profile" in config else manifest.policy
        )
        if (
            config.get("repository_key", manifest.repository_key) != manifest.repository_key
            or config.get("embedding_profile", embedding_profile) != embedding_profile
            or config.get("embedding_dimensions", embedder.dim) != embedder.dim
            or previous_policy != manifest.policy
        ):
            raise SnapshotError(
                "source identity/embedding profile differs; use a versioned source/index"
            )
        source.config_json = {
            **config,
            "repository_key": manifest.repository_key,
            "embedding_profile": embedding_profile,
            "embedding_dimensions": embedder.dim,
            "chunking_policy": manifest.policy,
        }
        snapshot = repo.find(source_id, manifest.commit)
        if snapshot is None:
            snapshot = RepositorySnapshot(
                id=sid,
                workspace_id=workspace.id,
                source_id=source_id,
                repository_key=manifest.repository_key,
                commit_sha=manifest.commit,
                tree_sha=manifest.tree,
                manifest_sha256=manifest.digest,
                embedding_profile=embedding_profile,
                expected_head=source.sync_cursor,
                state="staging",
            )
            repo.add_rows(snapshot, expected_docs, expected_chunks)
        elif (
            snapshot.manifest_sha256 != manifest.digest
            or snapshot.embedding_profile != embedding_profile
        ):
            raise SnapshotError("same commit was staged with different content/policy/profile")
        if snapshot.state == "ready" and source.sync_cursor != manifest.commit and not restore:
            raise SnapshotError("retired snapshot requires explicit restore")
        with stage("staging_commit"):
            session.commit()  # Durable staging exists before any external vector write.
        # Fresh transient expectations cannot be mutated through persisted ORM identities.
        _, expected_docs, expected_chunks = _expected_rows(
            manifest,
            workspace_id=workspace.id,
            source_id=source_id,
        )
        source = repo.source(knowledge_base_id, source_id, lock=True)
        if source is None:
            raise SnapshotError("repository source disappeared")
        expected_head = snapshot.expected_head
        if source.sync_cursor == manifest.commit or (snapshot.state == "ready" and restore):
            expected_head = source.sync_cursor
        elif rebase_staged:
            expected_head = source.sync_cursor
            snapshot.expected_head = expected_head
        if source.sync_cursor != expected_head:
            raise SnapshotError("active commit changed; review and explicitly rebase staged work")
        documents, chunks = list(repo.documents(sid)), list(repo.chunks(sid))
        _check_rows(
            documents,
            expected_docs,
            (
                "workspace_id",
                "source_id",
                "snapshot_id",
                "repository_path",
                "blob_sha",
                "content_sha256",
                "text",
                "title",
                "external_id",
            ),
        )
        _check_rows(
            chunks,
            expected_chunks,
            (
                "workspace_id",
                "document_id",
                "ordinal",
                "text",
                "start_char",
                "end_char",
                "start_line",
                "end_line",
                "token_count",
            ),
        )
        build_developer_index(session, snapshot, documents, chunks, chunking_policy=manifest.policy)
        service = document_service(embedder)
        paths = {d.id: d.repository_path for d in documents}
        for offset in range(0, len(chunks), 32):
            batch = chunks[offset : offset + 32]
            with stage("embedding"):
                try:
                    vectors = service.embed_documents(
                        [
                            embedding_text(paths[c.document_id], c.text) if embed_titles else c.text
                            for c in batch
                        ],
                        scope=EmbeddingScope(workspace.id, knowledge_base_id, source_id),
                    )
                except EmbeddingError as exc:
                    raise SnapshotError(
                        "invalid embedding vectors or unavailable embedding provider"
                    ) from exc
            if len(vectors) != len(batch) or any(
                len(v) != embedder.dim
                or not all(math.isfinite(x) for x in v)
                or not any(x != 0 for x in v)
                for v in vectors
            ):
                raise SnapshotError("invalid embedding vectors")
            with stage("vector_upsert"):
                store.upsert(
                    snapshot_namespace(workspace.pinecone_namespace, sid),
                    [
                        VectorRecord(
                            str(c.id),
                            vector,
                            {
                                "workspace_id": str(workspace.id),
                                "knowledge_base_id": str(knowledge_base_id),
                                "document_id": str(c.document_id),
                                "repository_commit": manifest.commit,
                                "snapshot_id": str(sid),
                            },
                        )
                        for c, vector in zip(batch, vectors, strict=True)
                    ],
                )
            for chunk in batch:
                chunk.embedded_at = datetime.now(UTC)
        snapshot.state = "ready"
        session.flush()
        if not repo.activate(source_id, manifest.commit, expected_head):
            raise SnapshotError("publication lost its active-commit precondition")
        KnowledgeBaseRepository(session, workspace.id).touch_content(knowledge_base_id)
        with stage("activation_commit"):
            session.commit()  # Ready state + head pointer become visible together.
    except Exception:
        session.rollback()
        raise
    cleanup_pending = False
    try:
        with stage("retired_cleanup"):
            cleanup_retired(
                session,
                workspace=workspace,
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                store=store,
            )
    except Exception:
        session.rollback()
        cleanup_pending = True  # Publication already committed; rerunning repairs cleanup.
    return PublicationResult(
        source_id, sid, manifest.commit, len(expected_docs), len(expected_chunks), cleanup_pending
    )
