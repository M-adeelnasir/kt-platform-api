"""BM25 math, scope-safe statistics, deterministic fusion, and mode contracts."""

from __future__ import annotations

import math
from unittest.mock import Mock

import pytest

from ai.lexical import BM25Index, LexicalRecord, tokenize
from ai.retrieval import reciprocal_rank_fusion, retrieve_candidates
from vector.client import InMemoryVectorStore, VectorMatch, VectorRecord


def test_identifier_tokens_preserve_full_names_and_add_snake_and_camel_parts() -> None:
    assert tokenize("get_request_context HTTPServer FooBar") == [
        "get_request_context",
        "get",
        "request",
        "context",
        "httpserver",
        "http",
        "server",
        "foobar",
        "foo",
        "bar",
    ]
    assert "not" in tokenize("Tokens are NOT revoked")
    assert tokenize("__ ; --") == []


def test_bm25_matches_hand_calculated_term_frequency_and_length_normalization() -> None:
    index = BM25Index("ws", [LexicalRecord("a", "alpha alpha", {}), LexicalRecord("b", "beta", {})])
    result = index.query("ws", "alpha", top_k=2)
    assert [r.id for r in result] == ["a"]
    assert result[0].score == pytest.approx(math.log(2) * 2 * 2.2 / 3.5)
    assert index.query("ws", "alpha alpha", top_k=2) == result


def test_scope_filter_applies_before_bm25_statistics_and_results() -> None:
    local = [
        LexicalRecord("a", "alpha alpha", {"kb": "local"}),
        LexicalRecord("b", "beta", {"kb": "local"}),
    ]
    foreign = [LexicalRecord(f"private-{i}", "alpha " * 100, {"kb": "foreign"}) for i in range(20)]
    own = BM25Index("ws", local).query("ws", "alpha", top_k=5, metadata_filter={"kb": "local"})
    mixed = BM25Index("ws", local + foreign).query(
        "ws", "alpha", top_k=5, metadata_filter={"kb": "local"}
    )
    assert mixed == own


@pytest.mark.parametrize("text", ["", "  ", "!!!", "no_matching_identifier"])
def test_no_lexical_match_returns_no_arbitrary_zero_score_candidates(text: str) -> None:
    index = BM25Index("ws", [LexicalRecord("a", "different", {})])
    assert index.query("ws", text, top_k=5) == []


def test_duplicate_ids_and_wrong_namespace_rejected() -> None:
    record = LexicalRecord("a", "alpha", {})
    with pytest.raises(ValueError, match="unique"):
        BM25Index("ws", [record, record])
    with pytest.raises(ValueError, match="namespace"):
        BM25Index("ws", [record]).query("other", "alpha", top_k=1)


@pytest.mark.parametrize(
    "k1,b", [(0.0, 0.75), (float("nan"), 0.75), (1.2, 1.1), (1.2, float("inf"))]
)
def test_invalid_bm25_parameters_rejected(k1: float, b: float) -> None:
    with pytest.raises(ValueError):
        BM25Index("ws", [], k1=k1, b=b)


def test_metadata_copies_prevent_mutating_index_scope_through_inputs_or_outputs() -> None:
    metadata = {"kb": "local"}
    index = BM25Index("ws", [LexicalRecord("a", "alpha", metadata)])
    metadata["kb"] = "foreign"
    result = index.query("ws", "alpha", top_k=1, metadata_filter={"kb": "local"})
    result[0].metadata["kb"] = "foreign"
    assert index.query("ws", "alpha", top_k=1, metadata_filter={"kb": "local"})


def hit(identifier: str, score: float = 1.0) -> VectorMatch:
    return VectorMatch(identifier, score, {})


def test_rrf_uses_ranks_and_preserves_branch_provenance() -> None:
    result = reciprocal_rank_fusion(
        [[hit("a", 1000), hit("b", 0.001)], [hit("b", 7), hit("c", 6)]], top_k=3
    )
    assert [r.id for r in result] == ["b", "a", "c"]
    assert result[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert result[0].metadata["rrf_branch_0_rank"] == 2
    assert result[0].metadata["rrf_branch_1_rank"] == 1
    assert result[0].metadata["retrieval_score_type"] == "rrf"


def test_rrf_duplicates_get_no_extra_credit_and_ties_use_id() -> None:
    result = reciprocal_rank_fusion([[hit("a"), hit("a"), hit("b")]], top_k=3)
    assert result[0].score == pytest.approx(1 / 61)
    assert result[1].score == pytest.approx(1 / 63)
    assert [r.id for r in reciprocal_rank_fusion([[hit("z")], [hit("a")]], top_k=2)] == ["a", "z"]


def test_shared_pipeline_combines_branches_and_lexical_never_calls_embedding() -> None:
    lexical = BM25Index("ws", [LexicalRecord("b", "get_request_context", {"kb": "local"})])
    provider = Mock()
    provider.embed_query.return_value = [1.0, 0.0]
    store = InMemoryVectorStore()
    store.upsert(
        "ws",
        [
            VectorRecord("a", [1.0, 0.0], {"kb": "local"}),
            VectorRecord("b", [0.8, 0.2], {"kb": "local"}),
            VectorRecord("secret", [1.0, 0.0], {"kb": "foreign"}),
        ],
    )
    result = retrieve_candidates(
        "get_request_context",
        embedder=provider,
        store=store,
        namespace="ws",
        metadata_filter={"kb": "local"},
        top_k=1,
        mode="hybrid",
        lexical_index=lexical,
        candidate_k=2,
    )
    assert [r.id for r in result] == ["b"]
    provider.embed_query.assert_called_once()
    provider.reset_mock()
    result = retrieve_candidates(
        "get_request_context",
        embedder=provider,
        store=None,
        namespace="ws",
        top_k=1,
        mode="lexical",
        lexical_index=lexical,
    )
    assert result[0].id == "b"
    provider.embed_query.assert_not_called()


def test_empty_lexical_branch_retains_dense_order_and_no_implicit_failure_fallback() -> None:
    lexical = BM25Index("ws", [])
    provider, store = Mock(), Mock()
    provider.embed_query.return_value = [1.0]
    store.query.return_value = [hit("b"), hit("a")]
    result = retrieve_candidates(
        "query",
        embedder=provider,
        store=store,
        namespace="ws",
        top_k=2,
        mode="hybrid",
        lexical_index=lexical,
    )
    assert [r.id for r in result] == ["b", "a"]
    store.query.side_effect = RuntimeError("vector service unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        retrieve_candidates(
            "query",
            embedder=provider,
            store=store,
            namespace="ws",
            top_k=2,
            mode="hybrid",
            lexical_index=lexical,
        )


def test_invalid_hybrid_budget_rejected_before_embedding() -> None:
    provider = Mock()
    with pytest.raises(ValueError, match="candidate_k"):
        retrieve_candidates(
            "query",
            embedder=provider,
            store=None,
            namespace="ws",
            top_k=5,
            mode="hybrid",
            candidate_k=2,
            lexical_index=BM25Index("ws", []),
        )
    provider.embed_query.assert_not_called()
