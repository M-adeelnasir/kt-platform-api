"""Real SQL/API state transitions with manifest/model/vector test doubles.

Actual Git capture is tested separately; this suite deliberately controls object
IDs and model failures to exercise publication, retries, history, and isolation.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import JSON, MetaData, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ai.code_chunking import AST_POLICY, WORD_POLICY, ChunkPolicy
from ai.embedding_cache import EmbeddingCache, EmbeddingIdentity
from ai.rag import retrieve
from ai.reference_types import ReferenceSearchResult
from ai.types import LLMResult, SourceExcerpt, SourceFact
from app.deps import RequestContext, db_session, get_request_context
from app.main import create_app
from config.settings import Settings
from core.provenance import verified_sources
from core.repository_ingest import PublicationResult, publish_snapshot
from core.repository_snapshot import (
    SnapshotError,
    SnapshotFile,
    SnapshotManifest,
    blob_hash,
    text_hash,
)
from core.source_facts import source_fact_catalogues
from data.db import Base
from data.models import KnowledgeBase, Member, Source, Workspace
from data.repositories import ChunkRepository, DocumentRepository
from data.snapshots import SnapshotRepository
from vector.client import InMemoryVectorStore, VectorRecord
from vector.snapshots import SnapshotSearchView, snapshot_namespace


@dataclass
class Environment:
    session: Session
    workspace: Workspace
    kb: KnowledgeBase
    source: Source
    other_kb: KnowledgeBase
    member: Member


@pytest.fixture
def environment() -> Iterator[Environment]:
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    metadata = MetaData()
    for table in Base.metadata.sorted_tables:
        copied = table.to_metadata(metadata)
        for column in copied.c:
            if isinstance(column.type, JSONB):
                column.type = JSON()
    metadata.create_all(engine)
    with Session(engine, expire_on_commit=False) as session:
        ws = Workspace(id=uuid.uuid4(), name="test", pinecone_namespace="snapshots")
        kb = KnowledgeBase(id=uuid.uuid4(), workspace_id=ws.id, subject_person_name="test")
        other = KnowledgeBase(id=uuid.uuid4(), workspace_id=ws.id, subject_person_name="other")
        source = Source(
            id=uuid.uuid4(),
            workspace_id=ws.id,
            knowledge_base_id=kb.id,
            type="repository_snapshot",
            status="manual",
        )
        member = Member(id=uuid.uuid4(), workspace_id=ws.id, external_user_id="test")
        session.add_all([ws, kb, other, source, member])
        session.commit()
        yield Environment(session, ws, kb, source, other, member)
    engine.dispose()


def manifest(
    revision: str,
    files: dict[str, str] | None = None,
    *,
    policy: ChunkPolicy = WORD_POLICY,
    include: tuple[str, ...] = ("src",),
) -> SnapshotManifest:
    files = files if files is not None else {"src/a.py": f"scope_{revision} = True\n# café\n"}
    return SnapshotManifest(
        policy=policy,
        repository_key="test",
        commit=revision * 40,
        tree="d" * 40,
        include=include,
        files=tuple(
            SnapshotFile(path=path, text=text, blob=blob_hash(text), sha256=text_hash(text))
            for path, text in sorted(files.items())
        ),
    )


class Embedder:
    dim = 2

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FaultStore(InMemoryVectorStore):
    fail_upsert = False
    fail_cleanup = False

    def upsert(self, namespace: str, records: list[VectorRecord]) -> None:
        super().upsert(namespace, records)
        if self.fail_upsert:
            raise RuntimeError("write acknowledged late / connection dropped")

    def delete_namespace(self, namespace: str) -> None:
        if self.fail_cleanup:
            raise RuntimeError("cleanup unavailable")
        super().delete_namespace(namespace)


def publish(
    env: Environment, snapshot: SnapshotManifest, store: FaultStore, **options: bool
) -> PublicationResult:
    return publish_snapshot(
        env.session,
        workspace=env.workspace,
        knowledge_base_id=env.kb.id,
        source_id=env.source.id,
        manifest=snapshot,
        embedder=Embedder(),
        store=store,
        embedding_profile="stub-v1-dim2",
        **options,
    )


def view(env: Environment, store: FaultStore) -> SnapshotSearchView:
    active = SnapshotRepository(env.session, env.workspace.id).active_snapshots(env.kb.id, limit=9)
    return SnapshotSearchView(store, env.workspace.pinecone_namespace, [s.id for s in active])


def client(env: Environment) -> TestClient:
    app = create_app()
    app.dependency_overrides[db_session] = lambda: env.session
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        env.workspace, env.member
    )
    return TestClient(app)


def test_retry_is_idempotent_and_provenance_retains_original_unicode(
    environment: Environment,
) -> None:
    env, store = environment, FaultStore()
    first = publish(env, manifest("1"), store)
    second = publish(env, manifest("1"), store)
    assert first == second
    repo = SnapshotRepository(env.session, env.workspace.id)
    chunks = repo.chunks(first.snapshot_id)
    assert len(chunks) == 1 and len(repo.documents(first.snapshot_id)) == 1
    resolved = verified_sources(
        env.session,
        workspace_id=env.workspace.id,
        knowledge_base_id=env.kb.id,
        chunk_ids=[chunks[0].id],
    )
    source = resolved[chunks[0].id]
    assert source.text == "scope_1 = True\n# café"
    assert source.reference.path == "src/a.py" and source.reference.commit == "1" * 40
    assert source.reference.start_line == 1 and source.reference.end_line == 2
    assert source.is_current


def test_interrupted_indexing_cannot_crowd_out_current_search_and_retry_repairs(
    environment: Environment,
) -> None:
    env, store = environment, FaultStore()
    old = publish(env, manifest("1"), store)
    store.fail_upsert = True
    with pytest.raises(RuntimeError, match="connection dropped"):
        publish(env, manifest("2"), store)
    repo = SnapshotRepository(env.session, env.workspace.id)
    staged = repo.find(env.source.id, "2" * 40)
    assert staged is not None and staged.state == "staging"
    active = view(env, store).query(env.workspace.pinecone_namespace, [1.0, 0.0], top_k=1)
    assert [h.id for h in active] == [str(repo.chunks(old.snapshot_id)[0].id)]
    assert [
        c.text
        for c in ChunkRepository(env.session, env.workspace.id).list_for_kb(env.kb.id, limit=10)
    ] == [repo.chunks(old.snapshot_id)[0].text]
    store.fail_upsert = False
    new = publish(env, manifest("2"), store)
    assert new.snapshot_id == staged.id
    assert len(repo.chunks(new.snapshot_id)) == 1
    assert (
        store.query(snapshot_namespace(env.workspace.pinecone_namespace, old.snapshot_id), [1, 0])
        == []
    )


def test_update_delete_rename_cutover_keeps_old_citations_but_not_current_candidates(
    environment: Environment,
) -> None:
    env, store = environment, FaultStore()
    old = publish(
        env, manifest("1", {"src/a.py": "old_a = 1\n", "src/delete.py": "deleted = True\n"}), store
    )
    repo = SnapshotRepository(env.session, env.workspace.id)
    old_chunks = list(repo.chunks(old.snapshot_id))
    new = publish(env, manifest("2", {"src/renamed.py": "new_a = 2\n"}), store)
    current = ChunkRepository(env.session, env.workspace.id).list_for_kb(env.kb.id, limit=10)
    assert [c.text for c in current] == ["new_a = 2"]
    assert [
        d.repository_path
        for d in DocumentRepository(env.session, env.workspace.id).list_for_kb(env.kb.id)
    ] == ["src/renamed.py"]
    assert not {c.id for c in current} & {c.id for c in old_chunks}
    # Even corrupt old vector metadata cannot bypass authoritative active-revision scope.
    store.upsert(
        env.workspace.pinecone_namespace,
        [
            VectorRecord(
                str(old_chunks[0].id),
                [1.0, 0.0],
                {"knowledge_base_id": str(env.kb.id)},
            )
        ],
    )
    hits = view(env, store).query(env.workspace.pinecone_namespace, [1, 0], top_k=10)
    valid = ChunkRepository(env.session, env.workspace.id).get_many(
        [uuid.UUID(h.id) for h in hits],
        knowledge_base_id=env.kb.id,
    )
    assert set(valid) == {c.id for c in repo.chunks(new.snapshot_id)}
    api = client(env)
    for old_chunk in old_chunks:
        response = api.get(f"/knowledge-bases/{env.kb.id}/sources/chunks/{old_chunk.id}")
        assert response.status_code == 200 and not response.json()["is_current"]
        assert response.json()["reference"]["commit"] == old.commit
        assert (
            api.get(f"/knowledge-bases/{env.other_kb.id}/sources/chunks/{old_chunk.id}").status_code
            == 404
        )


def test_cleanup_failure_is_separate_from_published_state_and_retries_safely(
    environment: Environment,
) -> None:
    env, store = environment, FaultStore()
    old = publish(env, manifest("1"), store)
    store.fail_cleanup = True
    new = publish(env, manifest("2"), store)
    assert new.cleanup_pending
    assert store.query(
        snapshot_namespace(env.workspace.pinecone_namespace, old.snapshot_id), [1, 0]
    )
    repo = SnapshotRepository(env.session, env.workspace.id)
    assert [s.id for s in repo.active_snapshots(env.kb.id, limit=9)] == [new.snapshot_id]
    assert [h.id for h in view(env, store).query(env.workspace.pinecone_namespace, [1, 0])] == [
        str(c.id) for c in repo.chunks(new.snapshot_id)
    ]
    store.fail_cleanup = False
    assert not publish(env, manifest("2"), store).cleanup_pending
    assert not store.query(
        snapshot_namespace(env.workspace.pinecone_namespace, old.snapshot_id), [1, 0]
    )


def test_retired_revision_requires_explicit_restore(environment: Environment) -> None:
    env, store = environment, FaultStore()
    old = publish(env, manifest("1"), store)
    new = publish(env, manifest("2"), store)
    with pytest.raises(SnapshotError, match="explicit restore"):
        publish(env, manifest("1"), store)
    assert publish(env, manifest("1"), store, restore=True).snapshot_id == old.snapshot_id
    assert not store.query(
        snapshot_namespace(env.workspace.pinecone_namespace, new.snapshot_id), [1, 0]
    )


def test_head_conflict_requires_review_and_explicit_rebase(environment: Environment) -> None:
    env, store = environment, FaultStore()
    publish(env, manifest("1"), store)
    store.fail_upsert = True
    with pytest.raises(RuntimeError):
        publish(env, manifest("2"), store)
    store.fail_upsert = False
    publish(env, manifest("3"), store)
    with pytest.raises(SnapshotError, match="active commit changed"):
        publish(env, manifest("2"), store)
    rebased = publish(env, manifest("2"), store, rebase_staged=True)
    assert [
        s.id
        for s in SnapshotRepository(env.session, env.workspace.id).active_snapshots(
            env.kb.id, limit=9
        )
    ] == [rebased.snapshot_id]


def test_integrity_failure_blocks_generation_and_source_lookup(
    environment: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, store = environment, FaultStore()
    result = publish(env, manifest("1"), store)
    repo = SnapshotRepository(env.session, env.workspace.id)
    document = repo.documents(result.snapshot_id)[0]
    chunk = repo.chunks(result.snapshot_id)[0]
    document.text = "tampered source"
    env.session.commit()
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(retrieval_mode="lexical"))
    llm = Mock(side_effect=AssertionError("integrity failure must precede generation"))
    monkeypatch.setattr("ai.rag.get_llm", llm)
    api = client(env)
    assert api.get(f"/knowledge-bases/{env.kb.id}/sources/chunks/{chunk.id}").status_code == 409
    assert (
        api.post(f"/knowledge-bases/{env.kb.id}/ask", json={"question": "scope_1"}).status_code
        == 503
    )
    llm.assert_not_called()


def test_live_dense_citations_include_verified_source_reference(
    environment: Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, store = environment, FaultStore()
    result = publish(env, manifest("1"), store)
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(retrieval_mode="dense"))
    monkeypatch.setattr("ai.rag.get_embedder", Embedder)
    monkeypatch.setattr("ai.rag.get_vector_store", lambda: store)
    llm = Mock()
    llm.generate.return_value = LLMResult(
        text='{"answer":"The scope is enabled","citations":[1],"abstained":false}', model="stub"
    )
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    response = client(env).post(f"/knowledge-bases/{env.kb.id}/ask", json={"question": "scope_1"})
    assert response.status_code == 200
    citation = response.json()["citations"][0]
    assert citation["source"]["commit"] == result.commit
    assert citation["source"]["path"] == "src/a.py"
    assert client(env).get(citation["url"]).json()["text"] == "scope_1 = True\n# café"


def test_scope_and_empty_publication_preconditions(environment: Environment) -> None:
    env, store = environment, FaultStore()
    with pytest.raises(SnapshotError, match="not found"):
        publish_snapshot(
            env.session,
            workspace=env.workspace,
            knowledge_base_id=env.other_kb.id,
            source_id=env.source.id,
            manifest=manifest("1"),
            embedder=Embedder(),
            store=store,
            embedding_profile="stub-v1-dim2",
        )
    with pytest.raises(SnapshotError, match="allow_empty"):
        publish(env, manifest("1", {}), store)
    assert publish(env, manifest("1", {}), store, allow_empty=True).chunks == 0


def test_same_revision_changed_policy_or_body_is_rejected(environment: Environment) -> None:
    env, store = environment, FaultStore()
    result = publish(env, manifest("1"), store)
    with pytest.raises(SnapshotError, match="different content/policy"):
        publish(env, manifest("1", {"src/a.py": "changed"}), store)
    repo = SnapshotRepository(env.session, env.workspace.id)
    repo.chunks(result.snapshot_id)[0].text = "corrupt child"
    env.session.commit()
    with pytest.raises(SnapshotError, match="staged evidence differs"):
        publish(env, manifest("1"), store)


@pytest.mark.parametrize("reason", ["fanout", "profiles"])
def test_dense_snapshot_fanout_and_profile_guards_precede_embedding(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    env, store = environment, FaultStore()
    publish(env, manifest("1"), store)
    second = Source(
        id=uuid.uuid4(),
        workspace_id=env.workspace.id,
        knowledge_base_id=env.kb.id,
        type="repository_snapshot",
        status="manual",
    )
    env.session.add(second)
    env.session.commit()
    publish_snapshot(
        env.session,
        workspace=env.workspace,
        knowledge_base_id=env.kb.id,
        source_id=second.id,
        manifest=manifest("2"),
        embedder=Embedder(),
        store=store,
        embedding_profile="stub-v1-dim2" if reason == "fanout" else "different-space-dim2",
    )
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="dense",
            repository_max_active_sources=1 if reason == "fanout" else 8,
        ),
    )
    unavailable = Mock(side_effect=AssertionError("guard must precede embedding"))
    monkeypatch.setattr("ai.rag.get_embedder", unavailable)
    response = client(env).post(f"/knowledge-bases/{env.kb.id}/ask", json={"question": "scope"})
    assert response.status_code == 503
    unavailable.assert_not_called()


@pytest.mark.parametrize("field,value", [("start_char", -1), ("end_char", 99999), ("end_line", 99)])
def test_invalid_coordinates_and_foreign_workspace_cannot_resolve_evidence(
    environment: Environment,
    field: str,
    value: int,
) -> None:
    env, store = environment, FaultStore()
    result = publish(env, manifest("1"), store)
    chunk = SnapshotRepository(env.session, env.workspace.id).chunks(result.snapshot_id)[0]
    assert (
        verified_sources(
            env.session,
            workspace_id=uuid.uuid4(),
            knowledge_base_id=env.kb.id,
            chunk_ids=[chunk.id],
            current_only=False,
        )
        == {}
    )
    setattr(chunk, field, value)
    env.session.commit()
    assert (
        client(env).get(f"/knowledge-bases/{env.kb.id}/sources/chunks/{chunk.id}").status_code
        == 409
    )


@pytest.mark.parametrize(
    "vectors", [[], [[0.0, 0.0]], [[float("nan"), 0.0]], [[1.0]], [[float("inf"), 1.0]]]
)
def test_invalid_vectors_leave_durable_stage_unpublished(
    environment: Environment,
    vectors: list[list[float]],
) -> None:
    env, store = environment, FaultStore()
    provider = Mock(dim=2)
    provider.embed_documents.return_value = vectors
    with pytest.raises(SnapshotError, match="invalid embedding vectors"):
        publish_snapshot(
            env.session,
            workspace=env.workspace,
            knowledge_base_id=env.kb.id,
            source_id=env.source.id,
            manifest=manifest("1"),
            embedder=provider,
            store=store,
            embedding_profile="stub-v1-dim2",
        )
    repo = SnapshotRepository(env.session, env.workspace.id)
    stage = repo.find(env.source.id, "1" * 40)
    assert stage is not None and stage.state == "staging"
    assert repo.active_snapshots(env.kb.id, limit=9) == []
    assert ChunkRepository(env.session, env.workspace.id).list_for_kb(env.kb.id, limit=10) == []


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("document", "blob_sha", "b" * 40),
        ("document", "repository_path", "src/other.py"),
        ("snapshot", "commit_sha", "2" * 40),
        ("snapshot", "repository_key", "another-repository"),
        ("chunk", "ordinal", 9),
    ],
)
def test_mutated_reference_metadata_is_rejected(
    environment: Environment,
    target: str,
    field: str,
    value: str | int,
) -> None:
    env, store = environment, FaultStore()
    result = publish(env, manifest("1"), store)
    repo = SnapshotRepository(env.session, env.workspace.id)
    snapshot = repo.find(env.source.id, result.commit)
    chunk, document = repo.chunks(result.snapshot_id)[0], repo.documents(result.snapshot_id)[0]
    row = {"document": document, "snapshot": snapshot, "chunk": chunk}[target]
    setattr(row, field, value)
    env.session.commit()
    assert (
        client(env).get(f"/knowledge-bases/{env.kb.id}/sources/chunks/{chunk.id}").status_code
        == 409
    )


AST_SOURCE = (
    '# source header\nclass Example:\n    """Class context."""\n    value = 42\n'
    "    def first(self):\n        return self.value\n"
    "    def unique_second(self):\n        return self.first()\n"
    '\ndef unrelated():\n    return "outside parent"\n'
)


def test_ast_publication_parent_context_and_citations_keep_raw_source(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, store = environment, FaultStore()
    published = publish(env, manifest("1", {"src/code.py": AST_SOURCE}, policy=AST_POLICY), store)
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="lexical",
            parent_expansion_enabled=True,
            context_max_bytes=8000,
        ),
    )
    result = retrieve(
        env.session,
        workspace=env.workspace,
        knowledge_base_id=env.kb.id,
        query="unique_second",
        top_k=1,
    )
    assert {c.source.symbol for c in result if c.source} == {
        "Example",
        "Example.first",
        "Example.unique_second",
    }
    assert all(c.source and c.source.chunking_policy == AST_POLICY for c in result)
    assert len({c.parent_id for c in result}) == 1
    assert result[0].text.startswith("    def unique_second")
    assert all("outside parent" not in c.text for c in result)
    llm = Mock()
    llm.generate.return_value = LLMResult(
        text='{"answer":"The class sets value to 42","citations":[2],"abstained":false}',
        model="stub",
    )
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    response = client(env).post(
        f"/knowledge-bases/{env.kb.id}/ask", json={"question": "unique_second"}
    )
    assert response.status_code == 200
    citation = response.json()["citations"][0]
    assert citation["source"]["symbol"] == "Example"
    assert citation["source"]["commit"] == published.commit
    raw = client(env).get(citation["url"]).json()["text"]
    assert raw.startswith("class Example:") and "    value = 42\n" in raw


def test_ast_parent_capacity_fails_before_generation(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, store = environment, FaultStore()
    publish(env, manifest("1", {"src/code.py": AST_SOURCE}, policy=AST_POLICY), store)
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="lexical",
            parent_expansion_enabled=True,
            context_max_parent_children=2,
        ),
    )
    unavailable = Mock(side_effect=AssertionError("oversized parent must not reach generation"))
    monkeypatch.setattr("ai.rag.get_llm", unavailable)
    response = client(env).post(
        f"/knowledge-bases/{env.kb.id}/ask", json={"question": "unique_second"}
    )
    assert response.status_code == 503
    unavailable.assert_not_called()


def test_ast_syntax_rejection_and_policy_pin_prevent_partial_or_mixed_sources(
    environment: Environment,
) -> None:
    env, store = environment, FaultStore()
    with pytest.raises(SnapshotError, match="selected chunking policy"):
        publish(env, manifest("1", {"src/broken.py": "def broken(:\n"}, policy=AST_POLICY), store)
    repo = SnapshotRepository(env.session, env.workspace.id)
    assert repo.find(env.source.id, "1" * 40) is None
    publish(env, manifest("1"), store)
    with pytest.raises(SnapshotError, match="versioned source"):
        publish(env, manifest("2", {"src/code.py": AST_SOURCE}, policy=AST_POLICY), store)


def test_pre_ast_sources_without_policy_key_remain_word_versioned(environment: Environment) -> None:
    env, store = environment, FaultStore()
    published = publish(env, manifest("1"), store)
    env.source.config_json = {
        k: v for k, v in env.source.config_json.items() if k != "chunking_policy"
    }
    env.session.commit()
    chunk = SnapshotRepository(env.session, env.workspace.id).chunks(published.snapshot_id)[0]
    source = verified_sources(
        env.session,
        workspace_id=env.workspace.id,
        knowledge_base_id=env.kb.id,
        chunk_ids=[chunk.id],
    )[chunk.id]
    assert source.reference.chunking_policy == WORD_POLICY and source.reference.symbol is None
    with pytest.raises(SnapshotError, match="versioned source"):
        publish(env, manifest("2", {"src/code.py": AST_SOURCE}, policy=AST_POLICY), store)


@pytest.mark.parametrize("policy", [WORD_POLICY, AST_POLICY])
def test_current_source_fact_answers_use_scoped_exact_committed_source(
    environment: Environment, monkeypatch: pytest.MonkeyPatch, policy: ChunkPolicy
) -> None:
    import json

    env, store = environment, FaultStore()
    published = publish(
        env,
        manifest("1", {"src/code.py": "def retry(attempts=5): return attempts\n"}, policy=policy),
        store,
    )
    monkeypatch.setattr(
        "ai.rag.get_settings", lambda: Settings(retrieval_mode="lexical", verification_enabled=True)
    )
    retrieved = retrieve(
        env.session, workspace=env.workspace, knowledge_base_id=env.kb.id, query="retry", top_k=1
    )
    facts = retrieved[0].source_facts
    target = next(f for f in facts if f.parameter == "attempts")
    assert target.source.commit == published.commit
    raw = (
        client(env)
        .get(f"/knowledge-bases/{env.kb.id}/sources/chunks/{target.chunk_id}")
        .json()["text"]
    )
    assert "def retry(attempts=5)" in raw
    llm, nli = Mock(), Mock()
    llm.generate.return_value = LLMResult(
        text=json.dumps(
            {
                "claims": [{"kind": "source_fact", "fact_id": target.id, "citations": [1]}],
                "abstained": False,
            }
        ),
        model="stub",
    )
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    monkeypatch.setattr("ai.rag.get_nli", lambda: nli)
    response = client(env).post(f"/knowledge-bases/{env.kb.id}/ask", json={"question": "retry"})
    assert response.status_code == 200 and not response.json()["abstained"]
    assert response.json()["answer"] == target.text
    assert response.json()["claims"][0]["source_fact"]["source"]["commit"] == published.commit
    nli.score.assert_not_called()


def test_source_fact_catalogue_excludes_history_other_scopes_and_forged_refs(
    environment: Environment,
) -> None:
    from core.provenance import ProvenanceError

    env, store = environment, FaultStore()
    original = publish(env, manifest("1", {"src/code.py": "def f(a=1): pass\n"}), store)
    chunk_id = SnapshotRepository(env.session, env.workspace.id).chunks(original.snapshot_id)[0].id
    refs = verified_sources(
        env.session,
        workspace_id=env.workspace.id,
        knowledge_base_id=env.kb.id,
        chunk_ids=[chunk_id],
    )

    def catalog(ws_id: uuid.UUID, kb_id: uuid.UUID) -> dict[uuid.UUID, tuple[SourceFact, ...]]:
        return source_fact_catalogues(
            env.session, workspace_id=ws_id, knowledge_base_id=kb_id, sources=refs
        )

    assert catalog(uuid.uuid4(), env.kb.id) == {}
    assert catalog(env.workspace.id, env.other_kb.id) == {}
    assert catalog(env.workspace.id, env.kb.id)
    original_ref = refs[chunk_id]
    refs[chunk_id] = original_ref.model_copy(
        update={"reference": original_ref.reference.model_copy(update={"commit": "0" * 40})}
    )
    with pytest.raises(ProvenanceError, match="scoped"):
        catalog(env.workspace.id, env.kb.id)
    refs[chunk_id] = original_ref
    publish(env, manifest("2", {"src/code.py": "def f(a=2): pass\n"}), store)
    assert catalog(env.workspace.id, env.kb.id) == {}


@pytest.mark.parametrize("failure", ["syntax", "catalogue"])
def test_source_fact_admission_and_limits_do_not_silently_support_code(
    environment: Environment, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    env, store = environment, FaultStore()
    text = (
        "def broken(:\n"
        if failure == "syntax"
        else "def f(" + ",".join(f"a{i}={i}" for i in range(33)) + "): pass\n"
    )
    publish(env, manifest("1", {"src/code.py": text}), store)
    monkeypatch.setattr(
        "ai.rag.get_settings", lambda: Settings(retrieval_mode="lexical", verification_enabled=True)
    )
    if failure == "catalogue":
        unavailable = Mock(side_effect=AssertionError("no generation above budget"))
        monkeypatch.setattr("ai.rag.get_llm", unavailable)
        response = client(env).post(f"/knowledge-bases/{env.kb.id}/ask", json={"question": "f"})
        assert response.status_code == 503
        unavailable.assert_not_called()
    else:
        result = retrieve(
            env.session,
            workspace=env.workspace,
            knowledge_base_id=env.kb.id,
            query="broken",
            top_k=1,
        )
        assert result[0].source_facts == ()


class CacheProvider(Embedder):
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def document_identity(self) -> EmbeddingIdentity:
        return EmbeddingIdentity("local", "stub:1", "a" * 64, 2, "doc: ", "query: ")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return super().embed_documents(texts)


def test_snapshot_cache_reuses_computation_without_reusing_old_commit_evidence(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai.telemetry import collect_traces

    env, store = environment, FaultStore()
    provider, cache = CacheProvider(), EmbeddingCache()
    monkeypatch.setattr(
        "ai.providers.get_settings",
        lambda: Settings(embed_cache_enabled=True, embed_cache_model_digest="a" * 64),
    )
    monkeypatch.setattr("ai.providers.get_document_cache", lambda: cache)

    def run(revision: str, second: str) -> PublicationResult:
        return publish_snapshot(
            env.session,
            workspace=env.workspace,
            knowledge_base_id=env.kb.id,
            source_id=env.source.id,
            manifest=manifest(revision, {"src/a.py": "same = 1\n", "src/b.py": second}),
            embedder=provider,
            store=store,
            embedding_profile="stub-v1-dim2",
        )

    run("1", "value = 1\n")
    with collect_traces() as traces:
        result = run("2", "value = 2\n")
    assert provider.calls == [["same = 1", "value = 1"], ["value = 2"]]
    embedded = next(t for t in traces if t.operation == "document_embeddings")
    published = next(t for t in traces if t.operation == "repository_publish")
    assert embedded.parent_trace_id == published.trace_id
    assert embedded.counts["cache_hits"] == embedded.counts["cache_misses"] == 1
    refs = verified_sources(
        env.session,
        workspace_id=env.workspace.id,
        knowledge_base_id=env.kb.id,
        chunk_ids=[
            c.id
            for c in SnapshotRepository(env.session, env.workspace.id).chunks(result.snapshot_id)
        ],
    )
    assert len(refs) == 2 and all(
        r.is_current and r.reference.commit == "2" * 40 for r in refs.values()
    )


def test_ordinary_ingestion_cache_keeps_new_vector_ids_and_checks_source_scope(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.ingest import ingest_text

    env, store = environment, FaultStore()
    source = Source(
        id=uuid.uuid4(), workspace_id=env.workspace.id, knowledge_base_id=env.kb.id, type="upload"
    )
    env.session.add(source)
    env.session.commit()
    provider, cache = CacheProvider(), EmbeddingCache()
    monkeypatch.setattr(
        "ai.providers.get_settings",
        lambda: Settings(embed_cache_enabled=True, embed_cache_model_digest="a" * 64),
    )
    monkeypatch.setattr("ai.providers.get_document_cache", lambda: cache)
    monkeypatch.setattr("core.ingest.get_embedder", lambda: provider)
    monkeypatch.setattr("core.ingest.get_vector_store", lambda: store)
    results = [
        ingest_text(
            env.session,
            workspace=env.workspace,
            knowledge_base_id=env.kb.id,
            source_id=source.id,
            external_id=f"upload-{i}",
            title="public",
            text="same document",
        )
        for i in range(2)
    ]
    assert results[0].document_id != results[1].document_id
    assert provider.calls == [["same document"]]
    assert len(store.query(env.workspace.pinecone_namespace, [1.0, 0.0], top_k=10)) == 2
    with pytest.raises(ValueError, match="workspace/KB"):
        ingest_text(
            env.session,
            workspace=env.workspace,
            knowledge_base_id=env.other_kb.id,
            source_id=source.id,
            external_id="bad",
            title="bad",
            text="private",
        )
    assert len(provider.calls) == 1


@pytest.mark.parametrize("policy", [WORD_POLICY, AST_POLICY])
def test_symbol_tool_returns_current_definition_and_original_source_without_ai(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
    policy: ChunkPolicy,
) -> None:
    env, store = environment, FaultStore()
    publish(
        env,
        manifest(
            "1",
            {"src/code.py": "class Client:\n    async def fetch(self, n=5): return n\n"},
            policy=policy,
        ),
        store,
    )
    unavailable = Mock(side_effect=AssertionError("symbol tools must not call AI"))
    monkeypatch.setattr("ai.rag.get_embedder", unavailable)
    monkeypatch.setattr("ai.rag.get_llm", unavailable)
    response = client(env).get(
        f"/knowledge-bases/{env.kb.id}/symbols", params={"name": "Client.fetch"}
    )
    assert response.status_code == 200
    result = response.json()
    assert result["complete"] is False and len(result["matches"]) == 1
    fact = result["matches"][0]
    assert fact["operation"] == "python_definition" and fact["parameter"] is None
    assert fact["source"]["commit"] == "1" * 40 and fact["source"]["start_line"] == 2
    original = client(env).get(f"/knowledge-bases/{env.kb.id}/sources/chunks/{fact['chunk_id']}")
    assert original.status_code == 200 and "async def fetch" in original.json()["text"]
    unavailable.assert_not_called()


def test_symbol_tools_reject_history_wrong_scopes_and_support_explicit_filters(
    environment: Environment,
) -> None:
    env, store = environment, FaultStore()
    publish(env, manifest("1", {"src/a.py": "def retired(): pass\n"}), store)
    publish(
        env,
        manifest("2", {"src/a.py": "def current(): pass\n", "src/b.py": "def current(): pass\n"}),
        store,
    )
    api = client(env)
    route = f"/knowledge-bases/{env.kb.id}/symbols"
    assert api.get(route, params={"name": "retired"}).json()["matches"] == []
    assert len(api.get(route, params={"name": "current"}).json()["matches"]) == 2
    filtered = api.get(
        route, params={"name": "current", "path": "src/b.py", "source_id": str(env.source.id)}
    )
    assert len(filtered.json()["matches"]) == 1
    assert filtered.json()["matches"][0]["source"]["path"] == "src/b.py"
    assert (
        api.get(route, params={"name": "current", "source_id": str(uuid.uuid4())}).json()["matches"]
        == []
    )
    assert (
        api.get(f"/knowledge-bases/{env.other_kb.id}/symbols", params={"name": "current"}).json()[
            "matches"
        ]
        == []
    )
    assert (
        api.get(f"/knowledge-bases/{uuid.uuid4()}/symbols", params={"name": "current"}).status_code
        == 404
    )


@pytest.mark.parametrize(
    "params", [{"name": "f", "path": "../src/a.py"}, {"name": "f()"}, {"name": "x%"}]
)
def test_symbol_tool_rejects_nonliteral_names_and_paths(
    environment: Environment, params: dict[str, str]
) -> None:
    assert (
        client(environment)
        .get(f"/knowledge-bases/{environment.kb.id}/symbols", params=params)
        .status_code
        == 422
    )


def test_symbol_tool_marks_unsupported_ambiguous_and_partial_definitions_unresolved(
    environment: Environment,
) -> None:
    env, store = environment, FaultStore()
    publish(
        env,
        manifest(
            "1",
            {
                "src/a.py": "def repeated(): pass\ndef repeated(): pass\n",
                "src/b.py": "if True:\n    def conditional(): pass\n",
            },
        ),
        store,
    )
    api = client(env)
    for name in ("repeated", "conditional", "nonexistent"):
        result = api.get(f"/knowledge-bases/{env.kb.id}/symbols", params={"name": name}).json()
        assert result["matches"] == [] and result["complete"] is False


def test_symbol_tool_capacity_and_integrity_fail_explicitly(environment: Environment) -> None:
    env, store = environment, FaultStore()
    publish(
        env, manifest("1", {f"src/a{i:02}.py": "def shared(): pass\n" for i in range(33)}), store
    )
    api = client(env)
    assert (
        api.get(f"/knowledge-bases/{env.kb.id}/symbols", params={"name": "shared"}).status_code
        == 503
    )
    result = api.get(
        f"/knowledge-bases/{env.kb.id}/symbols", params={"name": "shared", "path": "src/a00.py"}
    )
    assert result.status_code == 200 and len(result.json()["matches"]) == 1
    chunk_id = uuid.UUID(result.json()["matches"][0]["chunk_id"])
    chunk = ChunkRepository(env.session, env.workspace.id).get_many(
        [chunk_id], knowledge_base_id=env.kb.id
    )[chunk_id]
    chunk.text += " tampered"
    env.session.commit()
    assert (
        api.get(
            f"/knowledge-bases/{env.kb.id}/symbols", params={"name": "shared", "path": "src/a00.py"}
        ).status_code
        == 503
    )


@pytest.mark.asyncio
async def test_official_mcp_workflow_uses_real_scoped_api_and_current_source(
    environment: Environment,
) -> None:
    import json

    import httpx

    mcp = pytest.importorskip("mcp")
    from core.code_tools import ReadOnlyCodeTools, ToolBinding
    from core.investigation import InvestigationState
    from scripts.mcp_code_tools import build_server

    env, store = environment, FaultStore()
    publish(env, manifest("1", {"src/a.py": "def target(a=5): return a\n"}), store)
    app = create_app()
    app.dependency_overrides[db_session] = lambda: env.session
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        env.workspace, env.member
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http:
        tools = ReadOnlyCodeTools(
            ToolBinding(base_url="http://testserver", knowledge_base_id=env.kb.id), client=http
        )
        async with mcp.Client(build_server(tools)) as agent:
            result = await agent.call_tool(
                "kt_investigate_symbol_v1", {"target": {"name": "target"}}
            )
            assert not result.is_error
            state = InvestigationState.model_validate_json(json.dumps(result.structured_content))
            assert state.status == "complete" and state.calls_used == 2
            assert state.evidence is not None and state.evidence.reference.commit == "1" * 40


@pytest.mark.parametrize("policy", [WORD_POLICY, AST_POLICY])
def test_references_cross_files_keep_exact_revision_spans_and_scope(
    environment: Environment,
    policy: ChunkPolicy,
) -> None:
    env, store = environment, FaultStore()
    files = {
        "src/pkg/target.py": "def work(n=5):\n    return n\n",
        "src/pkg/use.py": "from .target import work as run\nlabel='café'; run()\n",
        "src/pkg/broken.py": "def work(:\n",
        "outside.py": "from pkg.target import work\nwork()\n",
    }
    if policy == AST_POLICY:
        # AST publication already rejects invalid syntax before any discovery request.
        files.pop("src/pkg/broken.py")
    publish(env, manifest("1", files, policy=policy, include=("src", "outside.py")), store)
    api = client(env)
    route = f"/knowledge-bases/{env.kb.id}/references"
    params = {
        "name": "work",
        "path": "src/pkg/target.py",
        "source_id": str(env.source.id),
        "module_root": "src",
    }
    response = api.get(route, params=params)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "ok" and result["complete"] is False
    assert result["files_checked"] == 2
    assert set(result["skipped_files"]) == (
        {"outside.py"} if policy == AST_POLICY else {"outside.py", "src/pkg/broken.py"}
    )
    assert [m["kind"] for m in result["matches"]] == ["import", "load"]
    assert result["matches"][1]["association"] == "candidate_only"
    for match in result["matches"]:
        ref = match["source"]
        assert ref["commit"] == "1" * 40
        assert files[ref["path"]][ref["start_char"] : ref["end_char"]] == match["spelling"]
        original = api.get(f"/knowledge-bases/{env.kb.id}/sources/chunks/{match['chunk_id']}")
        assert original.status_code == 200 and original.json()["is_current"] is True
    assert (
        api.get(route, params={**params, "source_id": str(uuid.uuid4())}).json()["status"]
        == "target_not_found"
    )
    assert (
        api.get(f"/knowledge-bases/{env.other_kb.id}/references", params=params).json()["matches"]
        == []
    )
    assert api.get(f"/knowledge-bases/{uuid.uuid4()}/references", params=params).status_code == 404
    publish(
        env, manifest("2", {"src/pkg/target.py": "def replacement(): pass\n"}, policy=policy), store
    )
    assert api.get(route, params=params).json()["status"] == "target_not_found"


@pytest.mark.parametrize("failure", ["documents", "integrity", "ruled_out_integrity", "modules"])
def test_references_fail_explicitly_for_capacity_integrity_and_ambiguous_modules(
    environment: Environment,
    failure: str,
) -> None:
    env, store = environment, FaultStore()
    files = {
        "pkg/target.py": "def work(): pass\n",
        "pkg/use.py": "from .target import work\nwork()\n",
    }
    if failure == "documents":
        files.update({f"pkg/extra{i}.py": "work = 1\n" for i in range(127)})
    elif failure == "ruled_out_integrity":
        files["pkg/other.py"] = "x = 1\n"
    elif failure == "modules":
        files["pkg/target/__init__.py"] = "x=1\n"
    pub = publish(env, manifest("1", files, include=("pkg",)), store)
    if failure.endswith("integrity"):
        path = "pkg/use.py" if failure == "integrity" else "pkg/other.py"
        document = next(
            d
            for d in SnapshotRepository(env.session, env.workspace.id).documents(pub.snapshot_id)
            if d.repository_path == path
        )
        document.text = (document.text or "") + "# tampered\n"
        env.session.commit()
    response = client(env).get(
        f"/knowledge-bases/{env.kb.id}/references",
        params={
            "name": "work",
            "path": "pkg/target.py",
            "source_id": str(env.source.id),
        },
    )
    assert response.status_code == 503


@pytest.mark.parametrize(
    "extra",
    [
        {"path": "../target.py"},
        {"module_root": "../src"},
        {"module_root": "elsewhere"},
        {"name": "work()"},
    ],
)
def test_references_reject_nonliteral_or_wrong_root_targets(
    environment: Environment,
    extra: dict[str, str],
) -> None:
    env = environment
    params = {"name": "work", "path": "pkg/target.py", "source_id": str(env.source.id), **extra}
    assert (
        client(env).get(f"/knowledge-bases/{env.kb.id}/references", params=params).status_code
        == 422
    )


@pytest.mark.asyncio
async def test_references_mcp_and_cli_share_actual_api_evidence(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    import httpx

    from ai.reference_types import ReferenceSearchResult, ReferenceTarget
    from core.code_tools import ReadOnlyCodeTools, ToolBinding
    from scripts.code_discovery import main as cli
    from scripts.mcp_code_tools import build_server

    mcp = pytest.importorskip("mcp")
    env, store = environment, FaultStore()
    publish(
        env,
        manifest(
            "1",
            {
                "pkg/target.py": "def work(): pass\n",
                "pkg/use.py": "from .target import work\nwork()\n",
            },
            include=("pkg",),
        ),
        store,
    )
    app = create_app()
    app.dependency_overrides[db_session] = lambda: env.session
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        env.workspace, env.member
    )
    target = ReferenceTarget(name="work", path="pkg/target.py", source_id=env.source.id)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http:
        tools = ReadOnlyCodeTools(
            ToolBinding(base_url="http://testserver", knowledge_base_id=env.kb.id), client=http
        )
        async with mcp.Client(build_server(tools)) as agent:
            result = await agent.call_tool(
                "kt_find_references_v1", {"target": target.model_dump(mode="json")}
            )
            assert not result.is_error
            parsed = ReferenceSearchResult.model_validate_json(
                json.dumps(result.structured_content)
            )
            assert parsed.status == "ok" and len(parsed.matches) == 2
    with client(env) as api:
        monkeypatch.setattr("scripts.code_discovery.httpx.Client", lambda **kw: api)
        assert (
            cli(
                [
                    "--base-url",
                    "http://testserver",
                    "--kb-id",
                    str(env.kb.id),
                    "find-references",
                    "work",
                    "--path",
                    target.path,
                    "--source-id",
                    str(env.source.id),
                ]
            )
            == 0
        )
    printed = ReferenceSearchResult.model_validate_json(capsys.readouterr().out)
    assert printed == parsed


@pytest.mark.parametrize("failure", ["missing", "revision"])
def test_reference_validation_refuses_a_changed_snapshot_view(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    from core import code_references

    env, store = environment, FaultStore()
    publish(
        env,
        manifest(
            "1",
            {
                "src/target.py": "def work(): pass\n",
                "src/use.py": "from src.target import work\nwork()\n",
            },
        ),
        store,
    )
    original = verified_sources

    def changed(
        session: Session,
        *,
        workspace_id: uuid.UUID,
        knowledge_base_id: uuid.UUID,
        chunk_ids: list[uuid.UUID],
    ) -> dict[uuid.UUID, SourceExcerpt]:
        # A controlled second-read change, analogous to a concurrent publication cutover.
        result = original(
            session,
            workspace_id=workspace_id,
            knowledge_base_id=knowledge_base_id,
            chunk_ids=chunk_ids,
        )
        if failure == "missing":
            result.pop(next(iter(result)))
        else:
            first = next(iter(result.values()))
            first.reference = first.reference.model_copy(update={"commit": "b" * 40})
        return result

    monkeypatch.setattr(code_references, "verified_sources", changed)
    response = client(env).get(
        f"/knowledge-bases/{env.kb.id}/references",
        params={
            "name": "work",
            "path": "src/target.py",
            "source_id": str(env.source.id),
        },
    )
    assert response.status_code == 503


def test_reference_repository_cannot_read_foreign_workspace(environment: Environment) -> None:
    from ai.reference_types import ReferenceTarget
    from core.code_references import find_references

    env, store = environment, FaultStore()
    publish(env, manifest("1", {"src/a.py": "def work(): pass\n"}), store)
    foreign = uuid.uuid4()
    assert (
        ChunkRepository(env.session, foreign).reference_documents(
            env.kb.id, env.source.id, limit=10
        )
        == []
    )
    documents = ChunkRepository(env.session, env.workspace.id).reference_documents(
        env.kb.id, env.source.id, limit=10
    )
    assert len(documents) == 1
    assert (
        ChunkRepository(env.session, foreign).reference_candidates(
            env.kb.id, env.source.id, [d[0] for d in documents], limit=10
        )
        == []
    )
    result = find_references(
        env.session,
        workspace_id=foreign,
        knowledge_base_id=env.kb.id,
        target=ReferenceTarget(name="work", path="src/a.py", source_id=env.source.id),
    )
    assert result.status == "target_not_found" and not result.matches


def _find_work(env: Environment, **target: object) -> ReferenceSearchResult:
    from ai.reference_types import ReferenceTarget
    from core.code_references import find_references

    return find_references(
        env.session,
        workspace_id=env.workspace.id,
        knowledge_base_id=env.kb.id,
        target=ReferenceTarget.model_validate(
            {"name": "work", "path": "src/target.py", "source_id": env.source.id, **target}
        ),
    )


def test_references_cover_a_source_far_larger_than_the_candidate_budget(
    environment: Environment,
) -> None:
    env = environment
    files = {f"src/other{i:03d}.py": f"value_{i} = {i}\n" for i in range(250)}
    files["src/target.py"] = "def work(): pass\n"
    files["src/zz_use.py"] = "from src.target import work\nwork()\n"
    publish(env, manifest("1", files), FaultStore())
    result = _find_work(env)
    assert [m.source.path for m in result.matches] == ["src/zz_use.py"] * 2
    assert (result.files_checked, result.files_ruled_out) == (2, 250)
    assert result.matches_found == 2 and result.complete is False


def test_references_report_a_cut_list_instead_of_failing(environment: Environment) -> None:
    env = environment
    files = {
        "src/target.py": "def work(): pass\n",
        "src/use.py": "from src.target import work\n" + "work()\n" * 100,
    }
    publish(env, manifest("1", files), FaultStore())
    result = _find_work(env)
    assert len(result.matches) == 64 and result.matches_found == 101


def test_one_file_over_its_parse_budget_does_not_hide_other_references(
    environment: Environment,
) -> None:
    env = environment
    files = {
        "src/target.py": "def work(): pass\n",
        "src/huge.py": "from src.target import work\n" + "x = 1\n" * 3000,
        "src/use.py": "from src.target import work\nwork()\n",
    }
    publish(env, manifest("1", files), FaultStore())
    result = _find_work(env)
    assert result.skipped_files == ["src/huge.py"]
    assert {m.source.path for m in result.matches} == {"src/use.py"}


def test_reexport_lookup_ignores_modules_that_only_share_an_importer(
    environment: Environment,
) -> None:
    env = environment
    files = {
        "src/target.py": "def work(): pass\n",
        "src/service.py": "from src.target import work\nwork()\n",
        "src/client.py": "from src import service\nservice.start()\n",
        "src/through.py": "from src.service import work\nwork()\n",
    }
    publish(env, manifest("1", files), FaultStore())
    result = _find_work(env, follow_reexports=True)
    assert {m.source.path for m in result.matches} == {"src/service.py", "src/through.py"}
    assert result.files_ruled_out == 1


def test_only_modules_involved_in_the_lookup_must_be_unambiguous(environment: Environment) -> None:
    env = environment
    files = {
        "src/target.py": "def work(): pass\n",
        "src/use.py": "from src.target import work\nwork()\n",
        "src/twin.py": "x = 1\n",
        "src/twin/__init__.py": "x = 1\n",
    }
    publish(env, manifest("1", files), FaultStore())
    assert _find_work(env).matches_found == 2


@pytest.mark.parametrize("policy", [WORD_POLICY, AST_POLICY])
def test_code_search_filters_current_python_and_exact_original_excerpts(
    environment: Environment,
    policy: ChunkPolicy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, store = environment, FaultStore()
    files = {
        "src/code/a.py": "# café\ndef needle_target(): return 1\n",
        "src/code/b.py": "# café\ndef needle_target(): return 1\n",
        "src/code_extra/c.py": "needle_target = 'outside'\n",
        "src/note.md": "needle_target\n",
    }
    publish(env, manifest("1", files, policy=policy), store)
    monkeypatch.setattr(
        "ai.rag.get_embedder", Mock(side_effect=AssertionError("no AI in code search"))
    )
    api = client(env)
    route = f"/knowledge-bases/{env.kb.id}/code-search"
    params = {"query": "needleTarget", "path_prefix": "src/code", "top_k": "1"}
    response = api.get(route, params=params)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "python_bm25" and result["complete"] is False
    assert result["candidate_chunks_checked"] == (4 if policy == AST_POLICY else 2)
    assert result["ranked_matches"] == 2
    assert result["has_more"] is True and len(result["matches"]) == 1
    again = api.get(route, params=params).json()
    assert again == result
    hit = result["matches"][0]
    assert hit["source"]["commit"] == "1" * 40 and hit["score"] > 0
    ref = hit["source"]
    assert files[ref["path"]][ref["start_char"] : ref["end_char"]] == hit["text"]
    assert hit["is_current"] and not hit["excerpt_truncated"]
    assert api.get(route, params={"query": "absent"}).json()["matches"] == []
    assert (
        api.get(route, params={"query": "needle", "source_id": str(uuid.uuid4())}).json()["heads"]
        == []
    )
    assert (
        api.get(
            f"/knowledge-bases/{env.other_kb.id}/code-search", params={"query": "needle"}
        ).json()["matches"]
        == []
    )
    assert (
        api.get(
            f"/knowledge-bases/{uuid.uuid4()}/code-search", params={"query": "needle"}
        ).status_code
        == 404
    )
    publish(
        env, manifest("2", {"src/code/a.py": "def replacement(): pass\n"}, policy=policy), store
    )
    assert api.get(route, params=params).json()["matches"] == []


@pytest.mark.parametrize("failure", ["documents", "integrity", "changed_view"])
def test_code_search_capacity_integrity_and_changed_view_fail_explicitly(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    from core import code_search

    env, store = environment, FaultStore()
    files = {"src/a.py": "needle = 1\n", "src/b.py": "unrelated = 1\n"}
    if failure == "documents":
        files.update({f"src/extra{i}.py": "x=1\n" for i in range(32)})
    pub = publish(env, manifest("1", files), store)
    if failure == "integrity":
        doc = next(
            d
            for d in SnapshotRepository(env.session, env.workspace.id).documents(pub.snapshot_id)
            if d.repository_path == "src/b.py"
        )
        doc.text = (doc.text or "") + "# tampered"
        env.session.commit()
    elif failure == "changed_view":
        monkeypatch.setattr(code_search, "verified_sources", lambda *a, **kw: {})
    api = client(env)
    route = f"/knowledge-bases/{env.kb.id}/code-search"
    assert api.get(route, params={"query": "needle"}).status_code == 503
    if failure == "documents":
        assert api.get(route, params={"query": "needle", "path": "src/a.py"}).status_code == 200


@pytest.mark.parametrize(
    "extra",
    [
        {"path": "../src/a.py"},
        {"path_prefix": "src/"},
        {"path": "src/note.md"},
        {"path": "src/a.py", "path_prefix": "src"},
        {"query": "!!!"},
        {"top_k": "11"},
    ],
)
def test_code_search_bad_queries_and_paths_are_rejected(
    environment: Environment, extra: dict[str, str]
) -> None:
    env = environment
    assert (
        client(env)
        .get(f"/knowledge-bases/{env.kb.id}/code-search", params={"query": "needle", **extra})
        .status_code
        == 422
    )


def test_code_search_literal_prefix_utf8_clipping_and_foreign_workspace(
    environment: Environment,
) -> None:
    from ai.code_search_types import CodeSearchRequest
    from core.code_search import search_code

    env, store = environment, FaultStore()
    text = "# " + "é" * 3500 + "\nneedle_target = 1\n"
    publish(
        env,
        manifest("1", {"src/a_b/code.py": text, "src/axb/code.py": "needle_target = 1\n"}),
        store,
    )
    api = client(env)
    result = api.get(
        f"/knowledge-bases/{env.kb.id}/code-search",
        params={"query": "needle_target", "path_prefix": "src/a_b"},
    ).json()
    assert result["candidate_chunks_checked"] == 1 and len(result["matches"]) == 1
    hit = result["matches"][0]
    assert hit["excerpt_truncated"] and len(hit["text"].encode("utf-8")) <= 4096
    ref = hit["source"]
    assert text[ref["start_char"] : ref["end_char"]] == hit["text"]
    assert ref["start_line"] == text.count("\n", 0, ref["start_char"]) + 1
    assert ref["end_line"] == text.count("\n", 0, ref["end_char"] - 1) + 1
    foreign = search_code(
        env.session,
        workspace_id=uuid.uuid4(),
        knowledge_base_id=env.kb.id,
        search=CodeSearchRequest(query="needle_target"),
    )
    assert not foreign.matches and not foreign.heads


@pytest.mark.asyncio
async def test_code_search_actual_api_cli_and_mcp_results_agree(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    import httpx

    from ai.code_search_types import CodeSearchRequest, CodeSearchResult
    from core.code_tools import ReadOnlyCodeTools, ToolBinding
    from scripts.code_discovery import main as cli
    from scripts.mcp_code_tools import build_server

    mcp = pytest.importorskip("mcp")
    env, store = environment, FaultStore()
    publish(env, manifest("1", {"src/a.py": "def needle_target(): pass\n"}), store)
    app = create_app()
    app.dependency_overrides[db_session] = lambda: env.session
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        env.workspace, env.member
    )
    search = CodeSearchRequest(query="needleTarget", source_id=env.source.id, path="src/a.py")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http:
        tools = ReadOnlyCodeTools(
            ToolBinding(base_url="http://testserver", knowledge_base_id=env.kb.id), client=http
        )
        direct = await tools.search_code(search)
        async with mcp.Client(build_server(tools)) as agent:
            result = await agent.call_tool(
                "kt_search_code_v1", {"search": search.model_dump(mode="json")}
            )
            assert not result.is_error
            observed = CodeSearchResult.model_validate_json(json.dumps(result.structured_content))
    assert len(observed.matches) == 1 and observed == direct
    with client(env) as api:
        monkeypatch.setattr("scripts.code_discovery.httpx.Client", lambda **kw: api)
        assert (
            cli(
                [
                    "--base-url",
                    "http://testserver",
                    "--kb-id",
                    str(env.kb.id),
                    "search-code",
                    search.query,
                    "--source-id",
                    str(env.source.id),
                    "--path",
                    search.path or "",
                ]
            )
            == 0
        )
    assert CodeSearchResult.model_validate_json(capsys.readouterr().out) == observed
