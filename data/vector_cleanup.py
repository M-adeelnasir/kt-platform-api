"""Durable, workspace-scoped vector deletion outbox."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select

from data.models import VectorCleanupJob
from data.repositories import ScopedRepository


class VectorCleanupRepository(ScopedRepository):
    def enqueue(
        self, knowledge_base_id: uuid.UUID, namespace: str, ids: Sequence[uuid.UUID]
    ) -> None:
        unique = list(dict.fromkeys(str(i) for i in ids))
        for start in range(0, len(unique), 256):
            self._session.add(
                VectorCleanupJob(
                    workspace_id=self.workspace_id,
                    knowledge_base_id=knowledge_base_id,
                    namespace=namespace,
                    vector_ids_json=unique[start : start + 256],
                )
            )
        self._session.flush()

    def pending_ids(self, limit: int) -> list[uuid.UUID]:
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("cleanup limit must be between 1 and 128")
        return list(
            self._session.scalars(
                select(VectorCleanupJob.id)
                .where(
                    VectorCleanupJob.workspace_id == self.workspace_id,
                )
                .order_by(
                    VectorCleanupJob.attempts, VectorCleanupJob.created_at, VectorCleanupJob.id
                )
                .limit(limit)
            ).all()
        )

    def claim(self, job_id: uuid.UUID) -> VectorCleanupJob | None:
        return self._session.scalars(
            select(VectorCleanupJob)
            .where(
                VectorCleanupJob.workspace_id == self.workspace_id,
                VectorCleanupJob.id == job_id,
            )
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        ).first()

    def count(self) -> int:
        return int(
            self._session.scalar(
                select(func.count())
                .select_from(VectorCleanupJob)
                .where(
                    VectorCleanupJob.workspace_id == self.workspace_id,
                )
            )
            or 0
        )

    def remove(self, job: VectorCleanupJob) -> None:
        if job.workspace_id != self.workspace_id:
            raise ValueError("cleanup job belongs to another workspace")
        self._session.delete(job)
