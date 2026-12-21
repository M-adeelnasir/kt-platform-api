"""Workspace-scoped immutable developer artifact persistence."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select

from data.models import DeveloperIndex, KnowledgeBase, RepositorySnapshot, Source
from data.repositories import ScopedRepository


class DeveloperIndexRepository(ScopedRepository):
    def store(self, row: DeveloperIndex) -> None:
        if row.workspace_id != self.workspace_id:
            raise ValueError("index workspace mismatch")
        existing = self._session.scalar(
            select(DeveloperIndex).where(
                DeveloperIndex.workspace_id == self.workspace_id,
                DeveloperIndex.snapshot_id == row.snapshot_id,
            )
        )
        if existing is None:
            self._session.add(row)
        elif (
            existing.payload_sha256 != row.payload_sha256
            or existing.payload_json != row.payload_json
        ):
            raise ValueError(
                "immutable developer index differs; rebuild requires a versioned artifact"
            )
        self._session.flush()

    def active(
        self, kb_id: uuid.UUID, source_id: uuid.UUID | None = None
    ) -> Sequence[DeveloperIndex]:
        stmt = (
            select(DeveloperIndex)
            .join(RepositorySnapshot)
            .join(Source, RepositorySnapshot.source_id == Source.id)
            .join(KnowledgeBase, Source.knowledge_base_id == KnowledgeBase.id)
            .where(
                DeveloperIndex.workspace_id == self.workspace_id,
                RepositorySnapshot.workspace_id == self.workspace_id,
                Source.workspace_id == self.workspace_id,
                KnowledgeBase.workspace_id == self.workspace_id,
                Source.knowledge_base_id == kb_id,
                Source.type == "repository_snapshot",
                Source.sync_cursor == RepositorySnapshot.commit_sha,
                RepositorySnapshot.state == "ready",
            )
        )
        if source_id is not None:
            stmt = stmt.where(Source.id == source_id)
        return self._session.scalars(stmt.order_by(DeveloperIndex.snapshot_id).limit(9)).all()
