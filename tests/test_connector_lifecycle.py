"""Connector refresh/delete publication, recovery, scope, and generated-content freshness."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast
from unittest.mock import Mock

import pytest
from sqlalchemy import JSON, Engine, MetaData, create_engine, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from ai.embedding_cache import EmbeddingCache, EmbeddingIdentity
from ai.types import GroundedAnswer
from config.settings import Settings
from connectors.base import NormalizedDoc
from core.ingest import IngestResult, delete_ingested_document, ingest_text_standalone
from core.provenance import ProvenanceError
from core.vector_cleanup import cleanup_pending_vectors
from data.db import Base
from data.models import (
    Document,
    KnowledgeBase,
    KnowledgeItem,
    QaQuery,
    Source,
    VectorCleanupJob,
    Workspace,
)
from data.repositories import (
    ChunkRepository,
    DocumentRepository,
    KnowledgeItemRepository,
    StaleKnowledgeError,
)
from data.vector_cleanup import VectorCleanupRepository
from vector.client import InMemoryVectorStore, VectorRecord


class Embedder:
    dim = 2
    calls = 0
    fail = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("PRIVATE provider payload")
        return [[1.0, 0.125] if "old" in text else [0.125, 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.125]

    def document_identity(self) -> EmbeddingIdentity:
        return EmbeddingIdentity("http://test", "fake", "a" * 64, 2, "", "")


class Store(InMemoryVectorStore):
    fail_upsert = False
    fail_delete = False

    def upsert(self, namespace: str, records: list[VectorRecord]) -> None:
        super().upsert(namespace, records)
        if self.fail_upsert:
            raise RuntimeError("PRIVATE failure after vector acknowledgement")

    def delete(self, namespace: str, ids: list[str]) -> None:
        if self.fail_delete:
            raise RuntimeError("PRIVATE vector backend error")
        super().delete(namespace, ids)


@dataclass
class Environment:
    sessions: sessionmaker[Session]
    workspace: uuid.UUID
    kb: uuid.UUID
    source: uuid.UUID
    other_kb: uuid.UUID
    embedder: Embedder
    store: Store
    cache: EmbeddingCache


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def env(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[Environment]:
    if request.param == "postgres":
        engine = cast(Engine, request.getfixturevalue("postgres_database"))
    else:
        engine = create_engine(
            "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
        metadata = MetaData()
        for table in Base.metadata.sorted_tables:
            copy = table.to_metadata(metadata)
            for column in copy.c:
                if isinstance(column.type, JSONB):
                    column.type = JSON()
        metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    with sessions.begin() as session:
        workspace = Workspace(id=uuid.uuid4(), name="lifecycle", pinecone_namespace="lifecycle")
        kb = KnowledgeBase(id=uuid.uuid4(), workspace_id=workspace.id, subject_person_name="test")
        other = KnowledgeBase(
            id=uuid.uuid4(), workspace_id=workspace.id, subject_person_name="other"
        )
        source = Source(
            id=uuid.uuid4(),
            workspace_id=workspace.id,
            knowledge_base_id=kb.id,
            type="google",
            encrypted_tokens=b"test-token-placeholder",
        )
        session.add(workspace)
        session.flush()
        session.add_all([kb, other])
        session.flush()
        session.add(source)
    embedder, store, cache = Embedder(), Store(), EmbeddingCache()
    settings = Settings(embed_cache_enabled=True, embed_cache_model_digest="a" * 64)
    monkeypatch.setattr("data.db.SessionLocal", sessions)
    monkeypatch.setattr("core.ingest.get_embedder", lambda: embedder)
    monkeypatch.setattr("core.ingest.get_vector_store", lambda: store)
    monkeypatch.setattr("core.ingest.get_settings", lambda: settings)
    monkeypatch.setattr("core.ingest.get_document_cache", lambda: cache)
    monkeypatch.setattr("ai.providers.get_settings", lambda: settings)
    monkeypatch.setattr("ai.providers.get_document_cache", lambda: cache)
    monkeypatch.setattr("core.vector_cleanup.get_vector_store", lambda: store)
    yield Environment(sessions, workspace.id, kb.id, source.id, other.id, embedder, store, cache)
    with sessions.begin() as session:
        persisted = session.get(Workspace, workspace.id)
        if persisted is not None:
            session.delete(persisted)
    if request.param == "sqlite":
        engine.dispose()


def ingest(
    env: Environment, text: str = "old content", *, title: str = "title", external: str = "drive:1"
) -> IngestResult:
    return ingest_text_standalone(
        workspace_id=env.workspace,
        knowledge_base_id=env.kb,
        source_id=env.source,
        external_id=external,
        title=title,
        text=text,
    )


def current_ids(env: Environment) -> set[uuid.UUID]:
    with env.sessions() as session:
        return {
            c.id for c in ChunkRepository(session, env.workspace).list_for_kb(env.kb, limit=100)
        }


def test_repeat_and_metadata_refresh_do_not_reembed_but_invalidate_old_artifacts(
    env: Environment,
) -> None:
    first = ingest(env)
    original = current_ids(env)
    with env.sessions.begin() as session:
        KnowledgeItemRepository(session, env.workspace).create(
            knowledge_base_id=env.kb, kind="overview", title="old overview", body="old"
        )
    assert ingest(env).outcome == "unchanged"
    assert env.embedder.calls == 1 and current_ids(env) == original
    assert ingest(env, title="renamed").outcome == "metadata_updated"
    assert env.embedder.calls == 1 and current_ids(env) == original
    with env.sessions() as session:
        assert KnowledgeItemRepository(session, env.workspace).list_for_kb(env.kb) == []
        assert len(session.scalars(select(KnowledgeItem)).all()) == 1
        doc = session.get(Document, first.document_id)
        assert doc is not None and doc.title == "renamed" and doc.ingestion_revision == 1


def test_changed_content_replaces_current_chunks_and_purges_process_cache(
    env: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai.rag import retrieve

    first = ingest(env)
    old_ids = current_ids(env)
    assert env.cache.retained[0] == 1
    assert ingest(env, "new content").outcome == "updated"
    new_ids = current_ids(env)
    assert new_ids and new_ids.isdisjoint(old_ids)
    assert env.cache.retained[0] == 1 and env.embedder.calls == 2
    with env.sessions() as session:
        workspace = session.get(Workspace, env.workspace)
        assert workspace is not None
        monkeypatch.setattr("ai.rag.get_embedder", lambda: env.embedder)
        monkeypatch.setattr("ai.rag.get_vector_store", lambda: env.store)
        monkeypatch.setattr("ai.rag.get_settings", lambda: Settings())
        results = retrieve(
            session, workspace=workspace, knowledge_base_id=env.kb, query="old", mode="dense"
        )
        assert results and all(r.text == "new content" for r in results)
        assert VectorCleanupRepository(session, env.workspace).count() == 1
        doc = session.get(Document, first.document_id)
        assert doc is not None and doc.ingestion_revision == 2
    assert len(env.store.query("lifecycle", [1, 0], top_k=10)) == 2
    assert cleanup_pending_vectors(env.workspace).completed == 1
    assert {m.id for m in env.store.query("lifecycle", [1, 0], top_k=10)} == {
        str(i) for i in new_ids
    }


def test_failed_external_write_rolls_back_sql_and_retry_reuses_staged_ids(env: Environment) -> None:
    first = ingest(env)
    old_ids = current_ids(env)
    env.store.fail_upsert = True
    with pytest.raises(RuntimeError):
        ingest(env, "new content")
    assert current_ids(env) == old_ids
    with env.sessions() as session:
        doc = session.get(Document, first.document_id)
        assert doc is not None and doc.text == "old content" and doc.ingestion_revision == 1
        assert VectorCleanupRepository(session, env.workspace).count() == 0
    pending_ids = {m.id for m in env.store.query("lifecycle", [1, 0], top_k=10)}
    env.store.fail_upsert = False
    ingest(env, "new content")
    assert {m.id for m in env.store.query("lifecycle", [1, 0], top_k=10)} == pending_ids
    assert cleanup_pending_vectors(env.workspace).pending == 0


def test_cleanup_failure_is_durable_and_safe_to_retry(env: Environment) -> None:
    ingest(env)
    ingest(env, "new content")
    env.store.fail_delete = True
    failed = cleanup_pending_vectors(env.workspace)
    assert (failed.completed, failed.failed, failed.pending) == (0, 1, 1)
    with env.sessions() as session:
        job = session.scalars(select(VectorCleanupJob)).one()
        assert job.attempts == 1 and job.last_error == "RuntimeError"
    env.store.fail_delete = False
    done = cleanup_pending_vectors(env.workspace)
    assert (done.completed, done.failed, done.pending) == (1, 0, 0)
    assert len(env.store.query("lifecycle", [1, 0], top_k=10)) == 1


def test_explicit_delete_and_restore_never_reuse_retired_vector_ids(env: Environment) -> None:
    first = ingest(env)
    original = current_ids(env)
    for expected in ("deleted", "missing"):
        with env.sessions.begin() as session:
            workspace = session.get(Workspace, env.workspace)
            assert workspace is not None
            result = delete_ingested_document(
                session,
                workspace=workspace,
                knowledge_base_id=env.kb,
                source_id=env.source,
                external_id="drive:1",
            )
            assert result.outcome == expected
    assert not current_ids(env)
    with env.sessions() as session:
        doc = session.get(Document, first.document_id)
        assert (
            doc is not None
            and doc.deleted_at is not None
            and doc.text == ""
            and doc.ingestion_revision == 2
        )
        assert DocumentRepository(session, env.workspace).list_for_kb(env.kb) == []
    ingest(env)
    assert current_ids(env).isdisjoint(original)
    assert cleanup_pending_vectors(env.workspace).completed == 1
    assert {m.id for m in env.store.query("lifecycle", [1, 0], top_k=10)} == {
        str(i) for i in current_ids(env)
    }


def test_empty_source_content_retires_old_chunks_without_embedding(env: Environment) -> None:
    ingest(env)
    assert ingest(env, "").outcome == "updated"
    assert not current_ids(env) and env.embedder.calls == 1
    assert cleanup_pending_vectors(env.workspace).completed == 1


def test_scope_and_cleanup_guards_protect_live_vectors(env: Environment) -> None:
    ingest(env)
    ids = current_ids(env)
    with env.sessions.begin() as session:
        VectorCleanupRepository(session, env.workspace).enqueue(env.kb, "lifecycle", list(ids))
    assert cleanup_pending_vectors(uuid.uuid4()).completed == 0
    assert cleanup_pending_vectors(env.workspace).completed == 1
    assert len(env.store.query("lifecycle", [1, 0], top_k=10)) == 1
    with pytest.raises(ValueError):
        ingest_text_standalone(
            workspace_id=env.workspace,
            knowledge_base_id=env.other_kb,
            source_id=env.source,
            external_id="drive:1",
            title="x",
            text="x",
        )
    with env.sessions.begin() as session:
        VectorCleanupRepository(session, env.workspace).enqueue(
            env.kb, "wrong-namespace", list(ids)
        )
    assert cleanup_pending_vectors(env.workspace).failed == 1
    assert len(env.store.query("lifecycle", [1, 0], top_k=10)) == 1


def test_synthesis_cannot_publish_outputs_from_an_older_content_revision(
    env: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core import synthesis

    ingest(env)
    changed = False

    def generate(subject: str, digest: str, artifact: object) -> str:
        nonlocal changed
        if not changed:
            ingest(env, "new content")
            changed = True
        return "draft from previous material"

    monkeypatch.setattr(synthesis, "_generate", generate)
    monkeypatch.setattr(synthesis, "_verify", lambda subject, digest, title, body: body)
    with pytest.raises(StaleKnowledgeError):
        synthesis.synthesize(env.workspace, env.kb)
    with env.sessions() as session:
        assert session.scalars(select(KnowledgeItem)).all() == []


def test_answer_generation_refuses_a_source_change_before_publication(
    env: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai import rag

    first = ingest(env)
    old_id = next(iter(current_ids(env)))
    monkeypatch.setattr(
        rag,
        "retrieve",
        lambda *a, **kw: [
            rag.RetrievedChunk(
                old_id,
                first.document_id,
                "old content",
                1,
                "title",
                None,
            )
        ],
    )

    def generate(*args: object, **kwargs: object) -> GroundedAnswer:
        ingest(env, "new content")
        return GroundedAnswer(answer="old content", citations=[], abstained=False)

    monkeypatch.setattr(rag, "generate_grounded_answer", generate)
    with env.sessions() as session:
        workspace = session.get(Workspace, env.workspace)
        assert workspace is not None
        with pytest.raises(ProvenanceError, match="changed"):
            rag.answer_question(
                session, workspace=workspace, knowledge_base_id=env.kb, question="what changed?"
            )
    with env.sessions() as session:
        assert session.scalars(select(QaQuery)).all() == []


def test_connector_sync_updates_deletes_and_keeps_last_success_on_error(
    env: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core import connectors

    connector = Mock()
    connector.refresh.return_value = None
    connector.sync.side_effect = lambda tokens: iter(connector.documents)
    monkeypatch.setattr(connectors, "get_connector", lambda kind: connector)
    monkeypatch.setattr(connectors, "decrypt_json", lambda encrypted: {"access_token": "test"})
    connector.documents = [
        NormalizedDoc(external_id="drive:1", title="one", text="old content"),
        NormalizedDoc(external_id="drive:2", title="two", text="old content"),
    ]
    first = connectors.sync_source(env.workspace, env.source)
    assert (first.fetched, first.ingested, first.chunks) == (2, 2, 2)
    connector.documents = [
        NormalizedDoc(external_id="drive:1", title="one", text="new content"),
        NormalizedDoc(external_id="drive:2", title="", text="", deleted=True),
        NormalizedDoc(external_id="drive:missing", title="", text="", deleted=True),
    ]
    refreshed = connectors.sync_source(env.workspace, env.source)
    assert (
        refreshed.updated,
        refreshed.deleted,
        refreshed.unchanged,
        refreshed.cleanup_pending,
    ) == (1, 1, 1, 0)
    with env.sessions() as session:
        source = session.get(Source, env.source)
        assert source is not None
        last_success = source.last_synced_at
    env.embedder.fail = True
    connector.documents = [NormalizedDoc(external_id="drive:1", title="one", text="another update")]
    failed = connectors.sync_source(env.workspace, env.source)
    assert len(failed.errors) == 1 and "PRIVATE" not in str(failed.errors)
    with env.sessions() as session:
        source = session.get(Source, env.source)
        assert source is not None and source.last_synced_at == last_success


def test_google_drive_emits_explicit_trash_and_empty_document_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.oauth2.credentials import Credentials

    from connectors import google

    service = Mock()
    service.files.return_value = service
    queries = []

    def listing(**kwargs: object) -> Mock:
        queries.append(kwargs["q"])
        files = (
            [{"id": "deleted"}]
            if kwargs["q"] == "trashed = true"
            else [{"id": "empty", "mimeType": "text/plain", "name": "empty"}]
        )
        response = Mock()
        response.execute.return_value = {"files": files}
        return response

    service.list.side_effect = listing
    service.get_media.return_value.execute.return_value = b""
    monkeypatch.setattr(google, "build", lambda *a, **kw: service)
    events = list(google.GoogleConnector()._sync_drive(cast(Credentials, Mock(spec=Credentials))))
    assert queries == ["trashed = false", "trashed = true"]
    assert [(e.external_id, e.text, e.deleted) for e in events] == [
        ("drive:empty", "", False),
        ("drive:deleted", "", True),
    ]


def test_busy_connector_sync_skips_without_fetching_or_releasing_another_lease(
    env: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import connectors

    owner = uuid.uuid4()
    with env.sessions.begin() as session:
        source = session.get(Source, env.source)
        assert source is not None
        source.sync_lease_id = owner
        source.sync_lease_expires_at = datetime.now(UTC) + timedelta(minutes=5)
    connector = Mock(side_effect=AssertionError("busy sources must not fetch"))
    monkeypatch.setattr(connectors, "get_connector", connector)
    assert connectors.sync_source(env.workspace, env.source).skipped_busy is True
    connector.assert_not_called()
    with env.sessions() as session:
        source = session.get(Source, env.source)
        assert source is not None and source.sync_lease_id == owner


def test_reclaimed_sync_lease_fences_older_worker_publication(
    env: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import connectors

    ingest(env)
    new_owner = uuid.uuid4()

    def stale_iterator(tokens: dict[str, object]) -> Iterator[NormalizedDoc]:
        # Simulate another worker reclaiming an expired lease while this provider was slow.
        with env.sessions.begin() as session:
            source = session.get(Source, env.source)
            assert source is not None
            source.sync_lease_id = new_owner
            source.sync_lease_expires_at = datetime.now(UTC) + timedelta(minutes=15)
        ingest(env, "new content")
        yield NormalizedDoc(external_id="drive:1", title="title", text="stale remote pull")

    connector = Mock()
    connector.refresh.return_value = None
    connector.sync.side_effect = stale_iterator
    monkeypatch.setattr(connectors, "get_connector", lambda kind: connector)
    monkeypatch.setattr(connectors, "decrypt_json", lambda value: {"access_token": "test"})
    with pytest.raises(connectors.SyncLeaseLost):
        connectors.sync_source(env.workspace, env.source)
    with env.sessions() as session:
        doc = DocumentRepository(session, env.workspace).get_by_external(env.source, "drive:1")
        source = session.get(Source, env.source)
        assert doc is not None and doc.text == "new content"
        assert source is not None and source.sync_lease_id == new_owner


def test_cleanup_retries_do_not_starve_new_work_and_batches_stay_bounded(env: Environment) -> None:
    with env.sessions.begin() as session:
        repo = VectorCleanupRepository(session, env.workspace)
        repo.enqueue(env.kb, "wrong-namespace", [uuid.uuid4()])
    assert cleanup_pending_vectors(env.workspace, limit=1).failed == 1
    with env.sessions.begin() as session:
        VectorCleanupRepository(session, env.workspace).enqueue(
            env.kb, "lifecycle", [uuid.uuid4() for _ in range(257)]
        )
        jobs = session.scalars(select(VectorCleanupJob)).all()
        assert sorted(len(j.vector_ids_json) for j in jobs) == [1, 1, 256]
    done = cleanup_pending_vectors(env.workspace, limit=2)
    assert done.completed == 2 and done.pending == 1


def test_synthesis_publishes_only_the_current_revision(
    env: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core import synthesis

    ingest(env)
    monkeypatch.setattr(synthesis, "_generate", lambda *a: "current supported summary")
    monkeypatch.setattr(synthesis, "_verify", lambda subject, digest, title, body: body)
    assert synthesis.synthesize(env.workspace, env.kb) == {"items": 4}
    with env.sessions() as session:
        items = KnowledgeItemRepository(session, env.workspace).list_for_kb(env.kb)
        assert len(items) == 4 and all(i.content_revision == 1 for i in items)
