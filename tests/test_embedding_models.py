"""Model input contracts and invalid vectors must fail before entering an index."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from ai.embedder import OllamaEmbedder
from evals.embedding_models import PROFILES


def adapter(
    monkeypatch: pytest.MonkeyPatch, vectors: list[list[float]]
) -> tuple[OllamaEmbedder, Mock]:
    client = Mock()
    client.embed.return_value = {"embeddings": vectors}
    monkeypatch.setattr("ai.embedder.Client", Mock(return_value=client))
    return OllamaEmbedder("http://model.test", "test:1", 2), client


def test_nomic_task_prefixes_and_no_silent_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder, client = adapter(monkeypatch, [[1.0, 0.0]])
    assert embedder.embed_query("question") == [1.0, 0.0]
    client.embed.assert_called_once_with(
        model="test:1", input=["search_query: question"], truncate=False
    )
    client.reset_mock()
    embedder.embed_documents(["source"])
    client.embed.assert_called_once_with(
        model="test:1", input=["search_document: source"], truncate=False
    )


def test_qwen_uses_query_instruction_and_unprefixed_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = Mock()
    client.embed.return_value = {"embeddings": [[1.0] * 1024]}
    monkeypatch.setattr("ai.embedder.Client", Mock(return_value=client))
    embedder = PROFILES["qwen3-0.6b"].build("http://model.test")
    embedder.embed_query("find function")
    query = client.embed.call_args.kwargs["input"][0]
    assert query.startswith("Instruct: ")
    assert query.endswith("\nQuery: find function")
    assert "search_query:" not in query
    embedder.embed_documents(["def source(): pass"])
    assert client.embed.call_args.kwargs["input"] == ["def source(): pass"]


@pytest.mark.parametrize(
    "vectors,reason",
    [
        ([], "count"),
        ([[1.0, 0.0], [1.0, 0.0]], "count"),
        ([[1.0]], "dimension"),
        ([[1.0, 0.0, 1.0]], "dimension"),
        ([[float("nan"), 1.0]], "non-finite"),
        ([[float("inf"), 1.0]], "non-finite"),
        ([[0.0, 0.0]], "nonzero"),
    ],
)
def test_invalid_embedding_response_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    vectors: list[list[float]],
    reason: str,
) -> None:
    embedder, _ = adapter(monkeypatch, vectors)
    with pytest.raises(ValueError, match=reason):
        embedder.embed_query("query")


def test_empty_document_batch_does_not_call_model(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder, client = adapter(monkeypatch, [])
    assert embedder.embed_documents([]) == []
    client.embed.assert_not_called()


def test_document_batch_preserves_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder, _ = adapter(monkeypatch, [[1.0, 0.0], [0.0, 1.0]])
    assert embedder.embed_documents(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]
