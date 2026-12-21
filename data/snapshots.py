"""Scoped snapshot persistence and the source-head publication precondition."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select, update

from data.models import Chunk, Document, KnowledgeBase, RepositorySnapshot, Source
from data.repositories import ScopedRepository


class SnapshotRepository(ScopedRepository):
    def add_rows(
        self, snapshot: RepositorySnapshot, documents: Sequence[Document], chunks: Sequence[Chunk]
    ) -> None:
        # These mappers intentionally have no ORM relationships. Explicit parent flushes
        # preserve FK order on PostgreSQL as well as databases with deferred enforcement.
        self._session.add(snapshot)
        self._session.flush()
        self._session.add_all(documents)
        self._session.flush()
        self._session.add_all(chunks)
        self._session.flush()

    def documents(self, snapshot_id: uuid.UUID) -> Sequence[Document]:
        return self._session.scalars(
            select(Document)
            .where(
                Document.workspace_id == self.workspace_id,
                Document.snapshot_id == snapshot_id,
            )
            .limit(1001)
        ).all()

    def source(
        self, knowledge_base_id: uuid.UUID, source_id: uuid.UUID, *, lock: bool = False
    ) -> Source | None:
        stmt = (
            select(Source)
            .join(KnowledgeBase, Source.knowledge_base_id == KnowledgeBase.id)
            .where(
                Source.id == source_id,
                Source.workspace_id == self.workspace_id,
                Source.knowledge_base_id == knowledge_base_id,
                KnowledgeBase.workspace_id == self.workspace_id,
                Source.type == "repository_snapshot",
            )
            .execution_options(populate_existing=True)
        )
        if lock:
            stmt = stmt.with_for_update(of=Source)
        return self._session.scalars(stmt).first()

    def find(self, source_id: uuid.UUID, commit: str) -> RepositorySnapshot | None:
        return self._session.scalars(
            select(RepositorySnapshot).where(
                RepositorySnapshot.workspace_id == self.workspace_id,
                RepositorySnapshot.source_id == source_id,
                RepositorySnapshot.commit_sha == commit,
            )
        ).first()

    def chunks(self, snapshot_id: uuid.UUID) -> Sequence[Chunk]:
        stmt = (
            select(Chunk)
            .join(Document, Chunk.document_id == Document.id)
            .join(
                RepositorySnapshot,
                Document.snapshot_id == RepositorySnapshot.id,
            )
            .where(
                Chunk.workspace_id == self.workspace_id,
                Document.workspace_id == self.workspace_id,
                RepositorySnapshot.workspace_id == self.workspace_id,
                RepositorySnapshot.id == snapshot_id,
            )
            .order_by(Document.repository_path, Chunk.ordinal)
        )
        return self._session.scalars(stmt.limit(4097)).all()

    def activate(self, source_id: uuid.UUID, commit: str, expected_head: str | None) -> bool:
        stmt = (
            update(Source)
            .where(
                Source.id == source_id,
                Source.workspace_id == self.workspace_id,
                Source.type == "repository_snapshot",
                Source.sync_cursor == expected_head,
            )
            .values(sync_cursor=commit)
            .execution_options(synchronize_session=False)
        )
        return bool(getattr(self._session.execute(stmt), "rowcount", 0) == 1)

    def active_snapshots(
        self, knowledge_base_id: uuid.UUID, *, limit: int, source_id: uuid.UUID | None = None
    ) -> Sequence[RepositorySnapshot]:
        stmt = (
            select(RepositorySnapshot)
            .join(Source, RepositorySnapshot.source_id == Source.id)
            .join(
                KnowledgeBase,
                Source.knowledge_base_id == KnowledgeBase.id,
            )
            .where(
                RepositorySnapshot.workspace_id == self.workspace_id,
                Source.workspace_id == self.workspace_id,
                KnowledgeBase.workspace_id == self.workspace_id,
                Source.knowledge_base_id == knowledge_base_id,
                Source.type == "repository_snapshot",
                Source.sync_cursor == RepositorySnapshot.commit_sha,
                RepositorySnapshot.state == "ready",
            )
            .order_by(Source.id)
            .limit(limit)
        )
        if source_id is not None:
            stmt = stmt.where(Source.id == source_id)
        return self._session.scalars(stmt).all()

    def retired_snapshot_ids(
        self,
        source_id: uuid.UUID,
        active_commit: str,
        *,
        after: uuid.UUID | None = None,
    ) -> Sequence[uuid.UUID]:
        stmt = select(RepositorySnapshot.id).where(
            RepositorySnapshot.workspace_id == self.workspace_id,
            RepositorySnapshot.source_id == source_id,
            RepositorySnapshot.state == "ready",
            RepositorySnapshot.commit_sha != active_commit,
        )
        if after is not None:
            stmt = stmt.where(RepositorySnapshot.id > after)
        return self._session.scalars(stmt.order_by(RepositorySnapshot.id).limit(256)).all()
