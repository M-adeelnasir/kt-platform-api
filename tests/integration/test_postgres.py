"""Real PostgreSQL migrations, MVCC visibility, constraints, and worker lock behavior."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from unittest.mock import Mock

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, inspect, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import sessionmaker

from ai.embedding_cache import EmbeddingCache
from config.settings import Settings
from connectors.base import NormalizedDoc
from core.ingest import ingest_text, ingest_text_standalone
from data.db import Base
from data.models import Document, KnowledgeBase, Source, Workspace
from data.repositories import ChunkRepository, KnowledgeBaseRepository, SourceRepository
from data.vector_cleanup import VectorCleanupRepository
from tests.test_connector_lifecycle import Embedder, Environment, Store

pytestmark = pytest.mark.postgres


@pytest.fixture
def pg_env(postgres_database: Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[Environment]:
    sessions = sessionmaker(bind=postgres_database, expire_on_commit=False, autoflush=False)
    workspace_id, kb_id, other_id, source_id = (uuid.uuid4() for _ in range(4))
    with sessions.begin() as session:
        session.add(
            Workspace(id=workspace_id, name="pg", pinecone_namespace="pg_" + workspace_id.hex)
        )
        session.flush()
        session.add_all(
            [
                KnowledgeBase(id=kb_id, workspace_id=workspace_id, subject_person_name="pg"),
                KnowledgeBase(id=other_id, workspace_id=workspace_id, subject_person_name="other"),
            ]
        )
        session.flush()
        session.add(
            Source(
                id=source_id,
                workspace_id=workspace_id,
                knowledge_base_id=kb_id,
                type="google",
                encrypted_tokens=b"test-placeholder",
            )
        )
    embedder, store = Embedder(), Store()
    monkeypatch.setattr("data.db.SessionLocal", sessions)
    monkeypatch.setattr("core.ingest.get_embedder", lambda: embedder)
    monkeypatch.setattr("core.ingest.get_vector_store", lambda: store)
    monkeypatch.setattr("core.ingest.get_settings", lambda: Settings())
    monkeypatch.setattr("ai.providers.get_settings", lambda: Settings())
    monkeypatch.setattr("core.vector_cleanup.get_vector_store", lambda: store)
    yield Environment(
        sessions, workspace_id, kb_id, source_id, other_id, embedder, store, EmbeddingCache()
    )
    with sessions.begin() as session:
        workspace = session.get(Workspace, workspace_id)
        assert workspace is not None
        session.delete(workspace)


def publish(env: Environment, value: str = "old content") -> None:
    ingest_text_standalone(
        workspace_id=env.workspace,
        knowledge_base_id=env.kb,
        source_id=env.source,
        external_id="drive:1",
        title="doc",
        text=value,
    )


def test_real_migration_chain_matches_current_models(postgres_database: Engine) -> None:
    with postgres_database.connect() as connection:
        assert str(connection.scalar(text("SELECT current_schema()"))).startswith("kt_it_")
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "e4f5a6b7c8d9"
        assert "vector_cleanup_jobs" in inspect(connection).get_table_names()
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []


def test_postgres_foreign_keys_are_enforced(pg_env: Environment) -> None:
    with pg_env.sessions() as session:
        session.add(
            Source(workspace_id=pg_env.workspace, knowledge_base_id=uuid.uuid4(), type="google")
        )
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()


def test_real_snapshot_index_publication_and_answer_assessment(pg_env: Environment) -> None:
    from ai.developer_search_types import DeveloperSearchRequest
    from ai.rag import _log
    from ai.types import GroundedAnswer
    from core.answer_history import answer_history
    from core.developer_search import search_developer_index
    from core.repository_ingest import publish_snapshot
    from data.models import DeveloperIndex
    from tests.test_repository_publication import manifest

    source_id = uuid.uuid4()
    with pg_env.sessions.begin() as session:
        session.add(
            Source(
                id=source_id,
                workspace_id=pg_env.workspace,
                knowledge_base_id=pg_env.kb,
                type="repository_snapshot",
            )
        )
    with pg_env.sessions() as session:
        workspace = session.get(Workspace, pg_env.workspace)
        assert workspace is not None
        published = publish_snapshot(
            session,
            workspace=workspace,
            knowledge_base_id=pg_env.kb,
            source_id=source_id,
            manifest=manifest("a", {"src/a.py": "def needle(): return 1\n"}),
            embedder=pg_env.embedder,
            store=pg_env.store,
            embedding_profile="pg-test-2",
        )
        assert session.get(DeveloperIndex, published.snapshot_id) is not None
        result = search_developer_index(
            session,
            workspace_id=pg_env.workspace,
            knowledge_base_id=pg_env.kb,
            search=DeveloperSearchRequest(query="needle", kind="symbol"),
        )
        assert result.matches[0].definitions[0].symbol == "needle"
        _log(
            session,
            workspace,
            pg_env.kb,
            "unknown",
            GroundedAnswer(answer="Unknown", abstained=True),
            1,
        )
        history = answer_history(session, workspace_id=pg_env.workspace, kb_id=pg_env.kb)
        assert history.items[0].assessment is not None and history.items[0].is_current is True


def test_refresh_is_atomic_to_other_database_connections(pg_env: Environment) -> None:
    publish(pg_env)
    with pg_env.sessions.begin() as writer:
        workspace = writer.get(Workspace, pg_env.workspace)
        assert workspace is not None
        ingest_text(
            writer,
            workspace=workspace,
            knowledge_base_id=pg_env.kb,
            source_id=pg_env.source,
            external_id="drive:1",
            title="doc",
            text="new content",
        )
        with pg_env.sessions() as reader:
            assert (
                reader.scalar(select(Document.text).where(Document.source_id == pg_env.source))
                == "old content"
            )
            assert VectorCleanupRepository(reader, pg_env.workspace).count() == 0
            assert [
                c.text
                for c in ChunkRepository(reader, pg_env.workspace).list_for_kb(pg_env.kb, limit=10)
            ] == ["old content"]
    with pg_env.sessions() as reader:
        assert (
            reader.scalar(select(Document.text).where(Document.source_id == pg_env.source))
            == "new content"
        )
        assert VectorCleanupRepository(reader, pg_env.workspace).count() == 1


def test_cleanup_workers_skip_rows_claimed_by_another_connection(pg_env: Environment) -> None:
    with pg_env.sessions.begin() as session:
        repo = VectorCleanupRepository(session, pg_env.workspace)
        repo.enqueue(pg_env.kb, "pg_" + pg_env.workspace.hex, [uuid.uuid4()])
        repo.enqueue(pg_env.kb, "pg_" + pg_env.workspace.hex, [uuid.uuid4()])
        first, second = repo.pending_ids(2)
    with pg_env.sessions.begin() as owner, pg_env.sessions.begin() as competitor:
        assert owner.scalar(text("SELECT pg_backend_pid()")) != competitor.scalar(
            text("SELECT pg_backend_pid()")
        )
        assert VectorCleanupRepository(owner, pg_env.workspace).claim(first) is not None
        assert VectorCleanupRepository(competitor, pg_env.workspace).claim(first) is None
        assert VectorCleanupRepository(competitor, pg_env.workspace).claim(second) is not None


def test_revision_lock_blocks_changes_but_allows_foreign_key_inserts(pg_env: Environment) -> None:
    with pg_env.sessions.begin() as owner:
        KnowledgeBaseRepository(owner, pg_env.workspace).require_revision(pg_env.kb, 0)
        with pg_env.sessions.begin() as writer:
            writer.execute(text("SET LOCAL lock_timeout = '300ms'"))
            writer.add(
                Source(workspace_id=pg_env.workspace, knowledge_base_id=pg_env.kb, type="upload")
            )
            writer.flush()  # FK KEY SHARE must remain compatible with NO KEY UPDATE.
        with pg_env.sessions() as blocked:
            blocked.execute(text("SET LOCAL lock_timeout = '200ms'"))
            with pytest.raises(DBAPIError) as error:
                KnowledgeBaseRepository(blocked, pg_env.workspace).touch_content(pg_env.kb)
            assert getattr(error.value.orig, "sqlstate", None) == "55P03"
            blocked.rollback()
    with pg_env.sessions.begin() as writer:
        assert KnowledgeBaseRepository(writer, pg_env.workspace).touch_content(pg_env.kb) == 1


def test_overlapping_syncs_fetch_once_and_release_the_owner(
    pg_env: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core import connectors

    entered, release = threading.Event(), threading.Event()
    calls = []

    def documents(tokens: dict[str, object]) -> Iterator[NormalizedDoc]:
        calls.append("fetch")
        entered.set()
        assert release.wait(5)
        yield NormalizedDoc(external_id="drive:1", title="doc", text="old content")

    connector = Mock()
    connector.refresh.return_value = None
    connector.sync.side_effect = documents
    monkeypatch.setattr(connectors, "get_connector", lambda kind: connector)
    monkeypatch.setattr(connectors, "decrypt_json", lambda value: {"access_token": "test"})
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(connectors.sync_source, pg_env.workspace, pg_env.source)
        try:
            assert entered.wait(5)
            assert connectors.sync_source(pg_env.workspace, pg_env.source).skipped_busy is True
        finally:
            release.set()
        assert first.result(timeout=5).ingested == 1
    assert calls == ["fetch"]
    with pg_env.sessions() as session:
        source = session.get(Source, pg_env.source)
        assert source is not None and source.sync_lease_id is None


def test_document_writers_wait_on_the_source_lock(pg_env: Environment) -> None:
    publish(pg_env)
    backend: Queue[int] = Queue()

    def competing_writer() -> None:
        with pg_env.sessions.begin() as session:
            backend.put(int(session.scalar(text("SELECT pg_backend_pid()"))))
            workspace = session.get(Workspace, pg_env.workspace)
            assert workspace is not None
            ingest_text(
                session,
                workspace=workspace,
                knowledge_base_id=pg_env.kb,
                source_id=pg_env.source,
                external_id="drive:1",
                title="doc",
                text="new content",
            )

    with ThreadPoolExecutor(max_workers=1) as executor:
        owner = pg_env.sessions()
        try:
            assert (
                SourceRepository(owner, pg_env.workspace).get(pg_env.source, lock=True) is not None
            )
            pending = executor.submit(competing_writer)
            pid = backend.get(timeout=5)
            deadline = time.monotonic() + 3
            waiting = False
            while time.monotonic() < deadline:
                with pg_env.sessions() as observer:
                    waiting = (
                        observer.scalar(
                            text("SELECT wait_event_type FROM pg_stat_activity WHERE pid=:pid"),
                            {"pid": pid},
                        )
                        == "Lock"
                    )
                if waiting:
                    break
                time.sleep(0.01)
            assert waiting, "competing writer never reached the PostgreSQL row lock"
        finally:
            owner.rollback()
            owner.close()
        pending.result(timeout=5)
    with pg_env.sessions() as reader:
        assert (
            reader.scalar(select(Document.text).where(Document.source_id == pg_env.source))
            == "new content"
        )
