"""OAuth connections and leased source synchronization with refresh/delete publication."""

from __future__ import annotations

import datetime
import logging
import uuid
from datetime import UTC

from sqlalchemy.orm import Session

from connectors import SyncStats, get_connector
from core.crypto import decrypt_json, encrypt_json
from core.employees import ensure_kb_for_employee
from core.ingest import delete_ingested_document, ingest_text
from core.vector_cleanup import cleanup_pending_vectors
from data.db import session_scope
from data.models import Source
from data.repositories import (
    EmployeeRepository,
    KnowledgeBaseRepository,
    SourceRepository,
    WorkspaceRepository,
)

logger = logging.getLogger(__name__)


def _sign_state(payload: dict[str, object]) -> str:
    # Fernet tokens are URL-safe and authenticated — good for an OAuth `state`.
    return encrypt_json(payload).decode("utf-8")


def _verify_state(state: str) -> dict[str, object]:
    return decrypt_json(state.encode("utf-8"))


def start_connection(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    employee_id: uuid.UUID,
    source_type: str,
) -> str:
    """Open the employee's KB, ensure a source row, and return the OAuth consent URL."""
    employee = EmployeeRepository(session, workspace_id).get(employee_id)
    if employee is None:
        raise ValueError("employee not found")

    kb = ensure_kb_for_employee(session, workspace_id, employee)
    source = SourceRepository(session, workspace_id).get_or_create(kb.id, type=source_type)
    source.status = "connecting"

    connector = get_connector(source_type)
    state = _sign_state({"source_id": str(source.id), "ws": str(workspace_id)})
    url, code_verifier = connector.auth_url(state)
    # Persist the PKCE verifier so the callback (a different request) can complete the exchange.
    source.config_json = {**(source.config_json or {}), "code_verifier": code_verifier}
    session.commit()
    return url


def complete_connection(state: str, code: str) -> uuid.UUID:
    """OAuth callback: exchange the code, store encrypted tokens. Returns the employee id."""
    data = _verify_state(state)
    source_id = uuid.UUID(str(data["source_id"]))
    workspace_id = uuid.UUID(str(data["ws"]))

    with session_scope() as session:
        source = SourceRepository(session, workspace_id).get(source_id)
        if source is None:
            raise ValueError("source not found")

        connector = get_connector(source.type)
        cv = (source.config_json or {}).get("code_verifier")
        code_verifier = str(cv) if cv else None
        tokens = connector.exchange_code(code, code_verifier=code_verifier)

        kb_early = KnowledgeBaseRepository(session, workspace_id).get(source.knowledge_base_id)
        # GitHub sync filters commits by the employee's username when known.
        if source.type == "github" and kb_early and kb_early.employee_id:
            emp = EmployeeRepository(session, workspace_id).get(kb_early.employee_id)
            if emp and emp.github_username:
                tokens["github_username"] = emp.github_username

        source.encrypted_tokens = encrypt_json(tokens)
        source.status = "connected"
        # Clear the one-time verifier now that it's used.
        source.config_json = {
            k: v for k, v in (source.config_json or {}).items() if k != "code_verifier"
        }
        session.flush()

        kb = KnowledgeBaseRepository(session, workspace_id).get(source.knowledge_base_id)
        employee_id = kb.employee_id if kb and kb.employee_id else None

    if employee_id is None:
        raise ValueError("source is not linked to an employee")
    return employee_id


class SyncLeaseLost(RuntimeError):
    pass


def _owned_source(
    session: Session, workspace_id: uuid.UUID, source_id: uuid.UUID, owner: uuid.UUID
) -> Source:
    source = SourceRepository(session, workspace_id).get(source_id, lock=True)
    if source is None or source.sync_lease_id != owner:
        raise SyncLeaseLost("connector sync ownership changed")
    source.sync_lease_expires_at = datetime.datetime.now(UTC) + datetime.timedelta(minutes=15)
    session.flush()
    return source


def sync_source(workspace_id: uuid.UUID, source_id: uuid.UUID) -> SyncStats:
    """Lease provider polling and fence publication against overlapping workers."""
    owner = uuid.uuid4()
    with session_scope() as session:
        source = SourceRepository(session, workspace_id).get(source_id, lock=True)
        if source is None or not source.encrypted_tokens:
            raise ValueError("source not found or not connected")
        expires = source.sync_lease_expires_at
        if expires is not None:
            expires = expires.replace(tzinfo=UTC) if expires.tzinfo is None else expires
        if (
            source.sync_lease_id is not None
            and expires is not None
            and expires > datetime.datetime.now(UTC)
        ):
            return SyncStats(skipped_busy=True)
        source.sync_lease_id = owner
        source.sync_lease_expires_at = datetime.datetime.now(UTC) + datetime.timedelta(minutes=15)
    try:
        return _sync_claimed_source(workspace_id, source_id, owner)
    finally:
        with session_scope() as session:
            source = SourceRepository(session, workspace_id).get(source_id, lock=True)
            if source is not None and source.sync_lease_id == owner:
                source.sync_lease_id, source.sync_lease_expires_at = None, None


def _sync_claimed_source(
    workspace_id: uuid.UUID, source_id: uuid.UUID, owner: uuid.UUID
) -> SyncStats:
    """Refresh connected source material; explicit deletion events retire current evidence."""
    stats = SyncStats()

    with session_scope() as session:
        workspace = WorkspaceRepository(session).get(workspace_id)
        source = _owned_source(session, workspace_id, source_id, owner)
        if workspace is None or source is None:
            raise ValueError("workspace or source not found")
        if not source.encrypted_tokens:
            raise ValueError("source is not connected")
        tokens = decrypt_json(source.encrypted_tokens)
        kb_id = source.knowledge_base_id
        source_type = source.type

    connector = get_connector(source_type)

    # Refresh the access token if the connector needs it (e.g. Atlassian's rotating tokens),
    # and persist the new token set so the next sync still works.
    refreshed = connector.refresh(tokens)
    if refreshed:
        tokens = refreshed
        with session_scope() as session:
            src = _owned_source(session, workspace_id, source_id, owner)
            if src is not None:
                src.encrypted_tokens = encrypt_json(tokens)

    for doc in connector.sync(tokens):
        stats.fetched += 1
        try:
            with session_scope() as session:
                _owned_source(session, workspace_id, source_id, owner)
                # Re-fetch workspace inside this session for the ingest call.
                ws = WorkspaceRepository(session).get(workspace_id)
                if ws is None:
                    raise ValueError("workspace disappeared")
                if doc.deleted:
                    result = delete_ingested_document(
                        session,
                        workspace=ws,
                        knowledge_base_id=kb_id,
                        source_id=source_id,
                        external_id=doc.external_id,
                    )
                else:
                    result = ingest_text(
                        session,
                        workspace=ws,
                        knowledge_base_id=kb_id,
                        source_id=source_id,
                        external_id=doc.external_id,
                        title=doc.title,
                        text=doc.text,
                        url=doc.url,
                        author=doc.author,
                    )
            # Count only after session_scope has successfully committed.
            if result.outcome == "created":
                stats.ingested += 1
                stats.chunks += result.chunk_count
            elif result.outcome in {"updated", "metadata_updated"}:
                stats.updated += 1
                if result.outcome == "updated":
                    stats.chunks += result.chunk_count
            elif result.outcome == "deleted":
                stats.deleted += 1
            else:
                stats.unchanged += 1
        except SyncLeaseLost:
            raise
        except Exception as exc:  # one doc failing shouldn't abort the whole sync
            logger.warning("ingest failed for %s: %s", doc.external_id, type(exc).__name__)
            stats.errors.append(f"{doc.external_id}: {type(exc).__name__}")

    stats.cleanup_pending = cleanup_pending_vectors(workspace_id).pending
    # A partial/failed fetch does not advertise a new successful synchronization time.
    with session_scope() as session:
        src = _owned_source(session, workspace_id, source_id, owner)
        if src is not None and not stats.errors:
            src.last_synced_at = datetime.datetime.now(UTC)

    return stats
