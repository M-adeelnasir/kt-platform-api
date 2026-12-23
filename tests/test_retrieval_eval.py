"""Exercise real dense ranking with deterministic vectors and stubbed DB hydration."""

from __future__ import annotations

import uuid
from unittest.mock import Mock

import pytest
from sqlalchemy.orm import Session

from ai.rag import retrieve
from ai.retrieval import retrieve_candidates
from data.models import Chunk, Document, Workspace
from evals.corpus import FixtureDoc
from evals.golden import GoldenQ
from evals.harness import run_eval, summarize
from evals.retrieval import RetrievalReport, run_retrieval_eval
from vector.client import InMemoryVectorStore, VectorRecord


class FixtureEmbedder:
    dim = 2

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "target" in t else [0.0, 1.0] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def test_retrieval_report_uses_actual_ranks_and_excludes_unanswerable_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The answer generator must never be called by the retrieval-only runner.
    generator = Mock(side_effect=AssertionError("generation must not run"))
    monkeypatch.setattr("evals.harness.generate_grounded_answer", generator)
    report = run_retrieval_eval(
        top_k=2,
        embedder=FixtureEmbedder(),
        corpus=[FixtureDoc("a", "A", "target"), FixtureDoc("b", "B", "other")],
        golden=[
            GoldenQ("first", True, "a"),
            GoldenQ("second", True, "b"),
            GoldenQ("unknown", False),
        ],
    )
    assert report.results[0].ranked_chunks == ["a:0", "b:0"]
    assert report.results[1].metrics.reciprocal_rank == 0.5
    assert report.summary()["document_mrr_at_k"] == 0.75
    assert report.summary()["document_ndcg_at_k"] == pytest.approx(0.8154648768)
    assert report.summary()["document_recall_at_k"] == 1.0
    assert report.summary()["scored_questions"] == 2
    assert report.summary()["unanswerable_excluded"] == 1
    assert report.results[2].metrics.recall is None
    generator.assert_not_called()


def test_repeated_document_chunks_are_collapsed_for_document_ranking() -> None:
    report = run_retrieval_eval(
        top_k=2,
        embedder=FixtureEmbedder(),
        corpus=[FixtureDoc("a", "A", "target|target"), FixtureDoc("b", "B", "other")],
        golden=[GoldenQ("query", True, "b")],
        chunker=lambda text: text.split("|"),
    )
    assert report.results[0].ranked_chunks == ["a:0", "a:1"]
    assert report.results[0].ranked_documents == ["a"]
    assert report.summary()["document_recall_at_k"] == 0.0


def test_empty_inputs_are_not_replaced_with_default_fixtures() -> None:
    report = run_retrieval_eval(corpus=[], golden=[], embedder=FixtureEmbedder())
    assert report.corpus_documents == report.indexed_chunks == 0
    assert report.summary()["scored_questions"] == 0
    assert report.summary()["document_mrr_at_k"] is None
    assert report.summary()["retrieval_p95_ms"] is None


@pytest.mark.parametrize("expected", [None, "missing"])
def test_bad_expected_document_fails_before_embedding(expected: str | None) -> None:
    with pytest.raises(ValueError, match="expected corpus document"):
        run_retrieval_eval(corpus=[], golden=[GoldenQ("bad", True, expected)])


def test_duplicate_corpus_ids_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        run_retrieval_eval(corpus=[FixtureDoc("a", "A", "x")] * 2, golden=[])


def test_unanswerable_cannot_declare_positive_judgment() -> None:
    with pytest.raises(ValueError, match="unanswerable"):
        run_retrieval_eval(golden=[GoldenQ("bad", False, "a")])


def test_legacy_eval_honors_empty_inputs_and_names_hit_rate_correctly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("evals.harness.get_embedder", FixtureEmbedder)
    assert run_eval(corpus=[], golden=[]) == []
    assert "document_hit_rate" in summarize([])
    assert "retrieval_recall" not in summarize([])


def test_live_retrieval_preserves_scope_and_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    workspace_id, kb_id, doc_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    first, second, wrong_kb, wrong_workspace = [uuid.uuid4() for _ in range(4)]
    store = InMemoryVectorStore()
    namespace = "test_workspace"
    store.upsert(
        namespace,
        [
            VectorRecord(str(first), [1.0, 0.0], {"knowledge_base_id": str(kb_id)}),
            VectorRecord(str(second), [0.8, 0.2], {"knowledge_base_id": str(kb_id)}),
            VectorRecord(str(wrong_kb), [1.0, 0.0], {"knowledge_base_id": "other"}),
        ],
    )
    store.upsert(
        "other_workspace",
        [VectorRecord(str(wrong_workspace), [1.0, 0.0], {"knowledge_base_id": str(kb_id)})],
    )
    chunks = Mock()
    chunks.get_many.return_value = {
        second: Chunk(id=second, document_id=doc_id, text="second"),
        first: Chunk(id=first, document_id=doc_id, text="first"),
    }
    documents = Mock()
    documents.get.return_value = Document(id=doc_id, title="Runbook", url="https://example.test")
    chunk_repository = Mock(return_value=chunks)
    document_repository = Mock(return_value=documents)
    monkeypatch.setattr("ai.rag.ChunkRepository", chunk_repository)
    monkeypatch.setattr("ai.rag.DocumentRepository", document_repository)
    monkeypatch.setattr("ai.rag.get_embedder", FixtureEmbedder)
    monkeypatch.setattr("ai.rag.get_vector_store", lambda: store)
    snapshots = Mock()
    snapshots.active_snapshots.return_value = []
    monkeypatch.setattr("ai.rag.SnapshotRepository", Mock(return_value=snapshots))
    session = Mock(spec=Session)

    result = retrieve(
        session,
        workspace=Workspace(id=workspace_id, pinecone_namespace=namespace),
        knowledge_base_id=kb_id,
        query="target",
        top_k=2,
        mode="dense",
    )
    assert [r.chunk_id for r in result] == [first, second]
    assert [r.title for r in result] == ["Runbook", "Runbook"]
    chunk_repository.assert_called_once_with(session, workspace_id)
    document_repository.assert_called_once_with(session, workspace_id)
    chunks.get_many.assert_called_once_with([first, second], knowledge_base_id=kb_id)
    documents.get.assert_called_once_with(doc_id)


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_invalid_candidate_budget_rejected(top_k: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        retrieve_candidates(
            "query",
            embedder=FixtureEmbedder(),
            store=InMemoryVectorStore(),
            namespace="ws",
            top_k=top_k,
        )


def test_missing_namespace_rejected_before_embedding() -> None:
    with pytest.raises(ValueError, match="namespace"):
        retrieve_candidates(
            "query", embedder=FixtureEmbedder(), store=InMemoryVectorStore(), namespace="", top_k=1
        )


def test_empty_report_latency_and_scores_are_unscored() -> None:
    summary = RetrievalReport(3, 0, 0, 0.0, []).summary()
    assert summary["retrieval_p50_ms"] is None
    assert summary["document_ndcg_at_k"] is None
