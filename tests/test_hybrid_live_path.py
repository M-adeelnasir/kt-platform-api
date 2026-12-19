"""Real SQL joins and FastAPI requests, using SQLite and stubbed AI/vector services.

JSONB DDL is adapted only on copied test metadata. This is not a PostgreSQL
integration/load test, but exercises actual repository queries instead of mocks.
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

from ai.rag import retrieve
from ai.reranker import RerankingError
from ai.types import LLMResult
from app.deps import RequestContext, db_session, get_request_context
from app.main import create_app
from config.settings import Settings
from data.db import Base
from data.models import Chunk, Document, KnowledgeBase, Member, Source, Workspace
from data.repositories import ChunkRepository
from vector.client import InMemoryVectorStore, VectorRecord


@dataclass
class Corpus:
    session: Session
    workspace: Workspace
    other_workspace: Workspace
    kb: KnowledgeBase
    other_kb: KnowledgeBase
    member: Member
    target: Chunk
    noise: Chunk
    secret: Chunk
    foreign: Chunk


@pytest.fixture
def corpus() -> Iterator[Corpus]:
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
        ws = Workspace(id=uuid.uuid4(), name="Local", pinecone_namespace="local")
        other = Workspace(id=uuid.uuid4(), name="Other", pinecone_namespace="other")
        member = Member(id=uuid.uuid4(), workspace_id=ws.id, external_user_id="local-member")
        kb = KnowledgeBase(id=uuid.uuid4(), workspace_id=ws.id, subject_person_name="Local")
        other_kb = KnowledgeBase(
            id=uuid.uuid4(), workspace_id=ws.id, subject_person_name="Other KB"
        )
        foreign_kb = KnowledgeBase(
            id=uuid.uuid4(), workspace_id=other.id, subject_person_name="Foreign"
        )
        session.add_all([ws, other, member, kb, other_kb, foreign_kb])
        chunks = []
        for owner, knowledge_base, body in [
            (ws, kb, "get_request_context resolves the seeded workspace"),
            (ws, kb, "billing jobs run nightly"),
            (ws, other_kb, "get_request_context PRIVATE other KB"),
            (other, foreign_kb, "get_request_context PRIVATE other workspace"),
        ]:
            source = Source(
                id=uuid.uuid4(),
                workspace_id=owner.id,
                knowledge_base_id=knowledge_base.id,
                type="upload",
            )
            document = Document(
                id=uuid.uuid4(),
                workspace_id=owner.id,
                source_id=source.id,
                external_id="source",
                title="Code",
            )
            chunk = Chunk(
                id=uuid.uuid4(),
                workspace_id=owner.id,
                document_id=document.id,
                ordinal=0,
                text=body,
            )
            session.add_all([source, document, chunk])
            chunks.append(chunk)
        session.commit()
        yield Corpus(session, ws, other, kb, other_kb, member, *chunks)
    engine.dispose()


def test_repository_queries_filter_workspace_and_kb(corpus: Corpus) -> None:
    repo = ChunkRepository(corpus.session, corpus.workspace.id)
    expected = {corpus.target.id, corpus.noise.id}
    assert {c.id for c in repo.list_for_kb(corpus.kb.id, limit=10)} == expected
    all_ids = [corpus.target.id, corpus.noise.id, corpus.secret.id, corpus.foreign.id]
    assert set(repo.get_many(all_ids, knowledge_base_id=corpus.kb.id)) == expected
    assert len(repo.list_for_kb(corpus.kb.id, limit=1)) == 1


def test_corrupt_cross_workspace_document_is_excluded(corpus: Corpus) -> None:
    document = corpus.session.get(Document, corpus.target.document_id)
    assert document is not None
    document.workspace_id = corpus.other_workspace.id
    corpus.session.commit()
    result = ChunkRepository(corpus.session, corpus.workspace.id).get_many(
        [corpus.target.id], knowledge_base_id=corpus.kb.id
    )
    assert result == {}


def test_lexical_path_reads_fresh_committed_text_without_ai_dependencies(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unavailable = Mock(side_effect=AssertionError("lexical search must not use AI/vector services"))
    monkeypatch.setattr("ai.rag.get_embedder", unavailable)
    monkeypatch.setattr("ai.rag.get_vector_store", unavailable)
    assert (
        retrieve(
            corpus.session,
            query="new_nonce",
            workspace=corpus.workspace,
            knowledge_base_id=corpus.kb.id,
            top_k=1,
            mode="lexical",
        )
        == []
    )
    corpus.target.text = "new_nonce is now the source identifier"
    corpus.session.commit()
    result = retrieve(
        corpus.session,
        query="new_nonce",
        workspace=corpus.workspace,
        knowledge_base_id=corpus.kb.id,
        top_k=1,
        mode="lexical",
    )
    assert result[0].chunk_id == corpus.target.id
    assert result[0].text == corpus.target.text
    unavailable.assert_not_called()


def client_for(corpus: Corpus) -> TestClient:
    app = create_app()
    app.dependency_overrides[db_session] = lambda: corpus.session
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        corpus.workspace, corpus.member
    )
    return TestClient(app)


def test_real_ask_route_uses_hybrid_and_cannot_cite_wrong_kb_vector_metadata(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(retrieval_mode="hybrid"))
    unavailable = Mock(side_effect=AssertionError("disabled reranking must not load a model"))
    monkeypatch.setattr("ai.rag.get_reranker", unavailable)
    store = InMemoryVectorStore()
    store.upsert(
        corpus.workspace.pinecone_namespace,
        [
            VectorRecord(str(chunk.id), [1.0, 0.0], {"knowledge_base_id": str(corpus.kb.id)})
            for chunk in (corpus.target, corpus.secret, corpus.foreign)
        ],
    )
    provider = Mock()
    provider.embed_query.return_value = [1.0, 0.0]
    monkeypatch.setattr("ai.rag.get_embedder", lambda: provider)
    monkeypatch.setattr("ai.rag.get_vector_store", lambda: store)
    llm = Mock()
    llm.generate.return_value = LLMResult(
        text='{"answer":"Resolves the seeded workspace","citations":[1],"abstained":false}',
        model="stub",
    )
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    response = client_for(corpus).post(
        f"/knowledge-bases/{corpus.kb.id}/ask", json={"question": "get_request_context"}
    )
    assert response.status_code == 200
    assert not response.json()["abstained"]
    assert [c["chunk_id"] for c in response.json()["citations"]] == [str(corpus.target.id)]
    assert "PRIVATE" not in llm.generate.call_args.args[0][1].content
    unavailable.assert_not_called()


def test_ask_route_returns_503_at_capacity_before_calling_models(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "ai.rag.get_settings", lambda: Settings(retrieval_mode="hybrid", lexical_max_chunks=1)
    )
    provider = Mock(side_effect=AssertionError("capacity must be checked before models"))
    monkeypatch.setattr("ai.rag.get_embedder", provider)
    response = client_for(corpus).post(
        f"/knowledge-bases/{corpus.kb.id}/ask", json={"question": "lookup"}
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Knowledge search is temporarily unavailable."
    provider.assert_not_called()


@pytest.mark.parametrize("fails", [False, True])
def test_live_reranking_scores_only_scoped_db_text_and_handles_failure(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="hybrid",
            rerank_enabled=True,
        ),
    )
    store = InMemoryVectorStore()
    store.upsert(
        corpus.workspace.pinecone_namespace,
        [
            VectorRecord(str(c.id), [1.0, 0.0], {"knowledge_base_id": str(corpus.kb.id)})
            for c in (corpus.noise, corpus.secret, corpus.foreign, corpus.target)
        ],
    )
    embedder, scorer, llm = Mock(), Mock(), Mock()
    embedder.embed_query.return_value = [1.0, 0.0]

    def score(query: str, documents: list[str]) -> list[float]:
        assert query == "get_request_context"
        assert set(documents) == {corpus.target.text, corpus.noise.text}
        assert all("PRIVATE" not in text for text in documents)
        if fails:
            raise RerankingError("inference deadline")
        return [10.0 if text == corpus.noise.text else 1.0 for text in documents]

    scorer.score.side_effect = score
    llm.generate.return_value = LLMResult(
        text='{"answer":"Billing runs nightly","citations":[1],"abstained":false}',
        model="stub",
    )
    monkeypatch.setattr("ai.rag.get_embedder", lambda: embedder)
    monkeypatch.setattr("ai.rag.get_vector_store", lambda: store)
    monkeypatch.setattr("ai.rag.get_reranker", lambda: scorer)
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    response = client_for(corpus).post(
        f"/knowledge-bases/{corpus.kb.id}/ask",
        json={"question": "get_request_context"},
    )
    scorer.score.assert_called_once()
    if fails:
        assert response.status_code == 503
        assert response.json()["detail"] == "Knowledge search is temporarily unavailable."
        llm.generate.assert_not_called()
    else:
        assert response.status_code == 200
        assert response.json()["citations"][0]["chunk_id"] == str(corpus.noise.id)
        # A final cutoff of one still scores the larger candidate pool first.
        result = retrieve(
            corpus.session,
            workspace=corpus.workspace,
            knowledge_base_id=corpus.kb.id,
            query="get_request_context",
            top_k=1,
        )
        assert [c.chunk_id for c in result] == [corpus.noise.id]
