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

from ai.chunking import chunk_text
from ai.context import EvidenceChunk, render_context
from ai.lexical_cache import LexicalIndexCache
from ai.nli import NliScores, VerificationError
from ai.rag import retrieve
from ai.reranker import RerankingError
from ai.retrieval import RetrievalCapacityError
from ai.types import LLMResult
from app.deps import RequestContext, db_session, get_request_context
from app.main import create_app
from config.settings import Settings
from data.db import Base
from data.models import Chunk, Document, KnowledgeBase, Member, Source, Workspace
from data.repositories import ChunkRepository, DocumentRepository, KnowledgeBaseRepository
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
    KnowledgeBaseRepository(corpus.session, corpus.workspace.id).touch_content(corpus.kb.id)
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
        "ai.rag.get_settings",
        lambda: Settings(retrieval_mode="hybrid", lexical_max_chunks=1, lexical_overflow="fail"),
    )
    provider = Mock(side_effect=AssertionError("capacity must be checked before models"))
    monkeypatch.setattr("ai.rag.get_embedder", provider)
    response = client_for(corpus).post(
        f"/knowledge-bases/{corpus.kb.id}/ask", json={"question": "lookup"}
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Knowledge search is temporarily unavailable."
    provider.assert_not_called()


def test_default_settings_find_an_identifier_that_dense_search_misses(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(_env_file=None))
    store = InMemoryVectorStore()
    store.upsert(
        corpus.workspace.pinecone_namespace,
        [VectorRecord(str(corpus.noise.id), [1.0, 0.0], {"knowledge_base_id": str(corpus.kb.id)})],
    )
    embedder = Mock()
    embedder.embed_query.return_value = [1.0, 0.0]
    monkeypatch.setattr("ai.rag.get_embedder", lambda: embedder)
    monkeypatch.setattr("ai.rag.get_vector_store", lambda: store)
    result = retrieve(
        corpus.session,
        workspace=corpus.workspace,
        knowledge_base_id=corpus.kb.id,
        query="get_request_context",
    )
    assert {r.chunk_id for r in result} == {corpus.target.id, corpus.noise.id}


def test_hybrid_uses_dense_search_alone_above_the_lexical_budget(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ai.telemetry import collect_traces

    monkeypatch.setattr(
        "ai.rag.get_settings", lambda: Settings(retrieval_mode="hybrid", lexical_max_chunks=1)
    )
    store = InMemoryVectorStore()
    store.upsert(
        corpus.workspace.pinecone_namespace,
        [VectorRecord(str(corpus.noise.id), [1.0, 0.0], {"knowledge_base_id": str(corpus.kb.id)})],
    )
    embedder = Mock()
    embedder.embed_query.return_value = [1.0, 0.0]
    monkeypatch.setattr("ai.rag.get_embedder", lambda: embedder)
    monkeypatch.setattr("ai.rag.get_vector_store", lambda: store)
    with collect_traces() as traces:
        result = retrieve(
            corpus.session,
            workspace=corpus.workspace,
            knowledge_base_id=corpus.kb.id,
            query="get_request_context",
        )
    assert [r.chunk_id for r in result] == [corpus.noise.id]
    assert any(t.counts.get("lexical_over_budget") == 1 for t in traces)
    with pytest.raises(RetrievalCapacityError):
        retrieve(
            corpus.session,
            workspace=corpus.workspace,
            knowledge_base_id=corpus.kb.id,
            query="get_request_context",
            mode="lexical",
        )


def test_lexical_index_is_reused_until_the_corpus_changes(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = LexicalIndexCache(100)
    monkeypatch.setattr("ai.rag.get_lexical_cache", lambda: cache)
    builds = Mock(side_effect=ChunkRepository.list_for_kb, autospec=True)
    monkeypatch.setattr(ChunkRepository, "list_for_kb", lambda *a, **k: builds(*a, **k))

    def search(knowledge_base_id: uuid.UUID) -> set[uuid.UUID]:
        return {
            r.chunk_id
            for r in retrieve(
                corpus.session,
                workspace=corpus.workspace,
                knowledge_base_id=knowledge_base_id,
                query="get_request_context",
                mode="lexical",
            )
        }

    assert search(corpus.kb.id) == search(corpus.kb.id) == {corpus.target.id}
    assert builds.call_count == 1
    assert search(corpus.other_kb.id) == {corpus.secret.id}
    assert builds.call_count == 2
    corpus.session.delete(corpus.target)
    corpus.session.commit()
    assert search(corpus.kb.id) == set()
    assert builds.call_count == 3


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


def test_search_headers_find_title_without_rewriting_citable_text(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = corpus.session.get(Document, corpus.target.document_id)
    assert document is not None
    document.title = "InvoiceLookup.md"
    corpus.session.commit()
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(retrieval_mode="lexical"))
    assert (
        retrieve(
            corpus.session,
            workspace=corpus.workspace,
            knowledge_base_id=corpus.kb.id,
            query="InvoiceLookup",
            top_k=1,
        )
        == []
    )
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="lexical",
            search_context_enabled=True,
        ),
    )
    result = retrieve(
        corpus.session,
        workspace=corpus.workspace,
        knowledge_base_id=corpus.kb.id,
        query="InvoiceLookup",
        top_k=1,
    )
    assert [c.chunk_id for c in result] == [corpus.target.id]
    assert result[0].text == corpus.target.text
    assert "InvoiceLookup" not in result[0].text


def test_markdown_section_headers_are_derived_from_matching_original_windows(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = corpus.session.get(Document, corpus.target.document_id)
    assert document is not None
    document.external_id, document.title = "runbook.md", "Runbook.md"
    document.text = "# deployment_omega\n" + "service details " * 650
    last = chunk_text(document.text)[-1]
    corpus.target.ordinal, corpus.target.text = last.ordinal, last.text
    assert "deployment_omega" not in last.text
    corpus.session.commit()
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="lexical",
            search_context_enabled=True,
        ),
    )
    result = retrieve(
        corpus.session,
        workspace=corpus.workspace,
        knowledge_base_id=corpus.kb.id,
        query="deployment_omega",
        top_k=1,
    )
    assert result[0].chunk_id == corpus.target.id
    assert result[0].text == last.text
    corpus.target.text = "older child content does not match the stored source"
    KnowledgeBaseRepository(corpus.session, corpus.workspace.id).touch_content(corpus.kb.id)
    corpus.session.commit()
    assert (
        retrieve(
            corpus.session,
            workspace=corpus.workspace,
            knowledge_base_id=corpus.kb.id,
            query="deployment_omega",
            top_k=1,
        )
        == []
    )


def test_context_repository_queries_recheck_scope_and_bound_markdown_in_sql(corpus: Corpus) -> None:
    document = corpus.session.get(Document, corpus.target.document_id)
    assert document is not None
    document.external_id, document.text = "runbook.md", "x" * 100
    corpus.session.commit()
    ids = [c.document_id for c in (corpus.target, corpus.noise, corpus.secret, corpus.foreign)]
    documents = DocumentRepository(corpus.session, corpus.workspace.id).search_documents(
        corpus.kb.id,
        ids,
        max_markdown_characters=10,
    )
    assert set(documents) == {corpus.target.document_id, corpus.noise.document_id}
    assert documents[document.id].markdown == "x" * 11  # overflow sentinel, not a parsed prefix
    chunks = ChunkRepository(corpus.session, corpus.workspace.id).get_by_positions(
        corpus.kb.id,
        [(doc, 0) for doc in ids],
    )
    assert {c.id for c in chunks} == {corpus.target.id, corpus.noise.id}


def test_parent_sibling_can_be_cited_by_original_id_after_scoped_fetch(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sibling = Chunk(
        id=uuid.uuid4(),
        workspace_id=corpus.workspace.id,
        document_id=corpus.target.document_id,
        ordinal=1,
        text="This companion passage documents the rollback procedure.",
    )
    outside = Chunk(
        id=uuid.uuid4(),
        workspace_id=corpus.workspace.id,
        document_id=corpus.target.document_id,
        ordinal=2,
        text="PRIVATE outside the selected parent group",
    )
    corrupt = Chunk(
        id=uuid.uuid4(),
        workspace_id=corpus.other_workspace.id,
        document_id=corpus.target.document_id,
        ordinal=3,
        text="PRIVATE corrupt tenant child",
    )
    corpus.session.add_all([sibling, outside, corrupt])
    corpus.session.commit()
    checked = ChunkRepository(corpus.session, corpus.workspace.id).get_by_positions(
        corpus.kb.id,
        [(corpus.target.document_id, i) for i in range(4)],
    )
    assert {c.id for c in checked} == {corpus.target.id, sibling.id, outside.id}
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="lexical",
            parent_expansion_enabled=True,
            context_max_bytes=2048,
        ),
    )
    result = retrieve(
        corpus.session,
        workspace=corpus.workspace,
        knowledge_base_id=corpus.kb.id,
        query="get_request_context",
        top_k=1,
    )
    assert [c.chunk_id for c in result] == [corpus.target.id, sibling.id]
    assert result[1].retrieval_role == "parent_context"
    assert result[0].parent_id == result[1].parent_id
    assert (
        len(
            render_context(
                [
                    EvidenceChunk(
                        str(c.chunk_id),
                        str(c.document_id),
                        i,
                        c.text,
                        c.title,
                    )
                    for i, c in enumerate(result)
                ]
            ).encode("utf-8")
        )
        <= 2048
    )
    llm = Mock()
    llm.generate.return_value = LLMResult(
        text='{"answer":"See the rollback procedure","citations":[2],"abstained":false}',
        model="stub",
    )
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    response = client_for(corpus).post(
        f"/knowledge-bases/{corpus.kb.id}/ask",
        json={"question": "get_request_context"},
    )
    assert response.status_code == 200
    assert response.json()["citations"][0]["chunk_id"] == str(sibling.id)
    prompt = llm.generate.call_args.args[0][1].content
    assert sibling.text in prompt and "PRIVATE" not in prompt


@pytest.mark.parametrize("reason", ["documents", "markdown"])
def test_search_header_capacity_is_explicit_before_ai_calls(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    document = corpus.session.get(Document, corpus.target.document_id)
    assert document is not None
    document.external_id, document.text = "large.md", "x" * 100
    corpus.session.commit()
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="hybrid",
            search_context_enabled=True,
            search_context_max_documents=1 if reason == "documents" else 128,
            search_context_max_markdown_characters=10,
        ),
    )
    unavailable = Mock(side_effect=AssertionError("header capacity must be checked before models"))
    monkeypatch.setattr("ai.rag.get_embedder", unavailable)
    response = client_for(corpus).post(
        f"/knowledge-bases/{corpus.kb.id}/ask",
        json={"question": "lookup"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Knowledge search is temporarily unavailable."
    unavailable.assert_not_called()


def test_empty_budget_abstains_without_slicing_source_or_calling_llm(
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus.target.text = "get_request_context " * 100
    corpus.session.commit()
    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(
            retrieval_mode="lexical",
            context_budget_enabled=True,
            context_max_bytes=256,
        ),
    )
    unavailable = Mock(side_effect=AssertionError("empty evidence must abstain before generation"))
    monkeypatch.setattr("ai.rag.get_llm", unavailable)
    response = client_for(corpus).post(
        f"/knowledge-bases/{corpus.kb.id}/ask",
        json={"question": "get_request_context"},
    )
    assert response.status_code == 200
    assert response.json()["abstained"]
    assert response.json()["citations"] == []
    unavailable.assert_not_called()


@pytest.mark.parametrize("outcome", ["supported", "contradicted", "unavailable"])
def test_claim_verifier_api_scope_and_explicit_failure(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    import json

    monkeypatch.setattr(
        "ai.rag.get_settings",
        lambda: Settings(retrieval_mode="lexical", verification_enabled=True),
    )
    provider = Mock()
    if outcome == "unavailable":
        provider.score.side_effect = VerificationError("provider deadline")
    else:
        provider.score.side_effect = lambda pairs: [
            NliScores(0.01, 0.98, 0.01) if outcome == "supported" else NliScores(0.98, 0.01, 0.01)
            for p in pairs
        ]
    monkeypatch.setattr("ai.rag.get_nli", lambda: provider)
    llm = Mock()
    llm.generate.return_value = LLMResult(
        text=json.dumps(
            {
                "claims": [
                    {"text": "The seeded workspace is resolved.", "citations": [1], "kind": "prose"}
                ],
                "abstained": False,
            }
        ),
        model="stub",
    )
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    response = client_for(corpus).post(
        f"/knowledge-bases/{corpus.kb.id}/ask",
        json={"question": "get_request_context"},
    )
    assert response.status_code == (503 if outcome == "unavailable" else 200)
    pairs = provider.score.call_args.args[0]
    assert all("PRIVATE" not in p.premise for p in pairs)
    if outcome != "unavailable":
        assert response.json()["verification"]["status"] == outcome
        assert response.json()["abstained"] == (outcome == "contradicted")
        if outcome == "contradicted":
            assert response.json()["claims"] == response.json()["citations"] == []
