"""Retry retired vector deletion after SQL publication; never remove a live SQL chunk."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from data.db import session_scope
from data.repositories import ChunkRepository, WorkspaceRepository
from data.vector_cleanup import VectorCleanupRepository
from vector import get_vector_store

logger = logging.getLogger(__name__)


@dataclass
class CleanupStats:
    completed: int = 0
    failed: int = 0
    pending: int = 0


def _process_one(workspace_id: uuid.UUID, job_id: uuid.UUID) -> bool | None:
    with session_scope() as session:
        repo = VectorCleanupRepository(session, workspace_id)
        job = repo.claim(job_id)
        if job is None:
            return None
        job.attempts += 1
        try:
            workspace = WorkspaceRepository(session).get(workspace_id)
            if workspace is None or job.namespace != workspace.pinecone_namespace:
                raise ValueError("cleanup namespace differs from workspace")
            if not 1 <= len(job.vector_ids_json) <= 256:
                raise ValueError("invalid vector cleanup batch")
            ids = [uuid.UUID(value) for value in job.vector_ids_json]
            live = ChunkRepository(session, workspace_id).existing_ids(ids)
            retired = [str(i) for i in ids if i not in live]
            if retired:
                get_vector_store().delete(job.namespace, retired)
        except Exception as exc:
            job.last_error = type(exc).__name__[:128]
            logger.warning("vector cleanup %s failed: %s", job.id, type(exc).__name__)
            return False
        repo.remove(job)
        return True


def cleanup_pending_vectors(workspace_id: uuid.UUID, *, limit: int = 32) -> CleanupStats:
    stats = CleanupStats()
    with session_scope() as session:
        ids = VectorCleanupRepository(session, workspace_id).pending_ids(limit)
    for job_id in ids:
        try:
            outcome = _process_one(workspace_id, job_id)
            stats.completed += outcome is True
            stats.failed += outcome is False
        except Exception as exc:
            stats.failed += 1
            logger.warning("vector cleanup transaction failed: %s", type(exc).__name__)
    with session_scope() as session:
        stats.pending = VectorCleanupRepository(session, workspace_id).count()
    return stats
