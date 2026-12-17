"""Ablation parity, reserved-split discipline, and real JSON report export."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import load_dataset
from evals.hybrid import main, quality_changes, run_ablations


class CountingEmbedder:
    dim = 2

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.documents = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents += len(texts)
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [1.0, 0.0]


def test_three_modes_share_one_corpus_embedding_and_only_query_dev() -> None:
    dataset = load_dataset(DEFAULT_DATASET)
    provider = CountingEmbedder()
    result = run_ablations(dataset, provider)
    dev = [q.question for q in dataset.questions if q.split == "dev"]
    assert provider.queries == dev + dev  # Dense and hybrid; lexical needs no embedding.
    assert provider.documents == result.passages == 79
    assert set(result.methods) == {"dense", "lexical", "hybrid"}
    assert all(len(rows) == 24 for rows in result.methods.values())
    paired = quality_changes(result.methods["dense"], result.methods["hybrid"])
    assert paired["scored_pairs"] == 20
    with pytest.raises(ValueError, match="question IDs"):
        quality_changes(result.methods["dense"], list(reversed(result.methods["hybrid"])))


def test_cli_exports_compact_provenance_hits_and_paired_metrics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = Mock()
    profile.model, profile.dimensions = "stub:1", 2
    profile.document_prefix, profile.query_prefix = "document: ", "query: "
    profile.build.return_value = CountingEmbedder()
    monkeypatch.setattr("evals.hybrid.PROFILES", {"nomic": profile})
    monkeypatch.setattr("evals.hybrid._digest", Mock(return_value="digest"))
    monkeypatch.setattr("evals.hybrid._git_output", Mock(return_value="revision"))
    monkeypatch.setattr("evals.hybrid.model_resources", Mock(return_value={}))
    output = tmp_path / "hybrid.json"
    assert main(["--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["split"] == "dev"
    assert payload["methods"]["hybrid"]["summary"]["scored_questions"] == 20
    assert payload["paired_vs_dense"]["hybrid"]["scored_pairs"] == 20
    row = payload["methods"]["hybrid"]["results"][0]
    assert "text" not in row["ranked_passages"][0]
    assert row["ranked_passages"][0]["passage_id"] == row["hits"][0]["id"]
    assert row["hits"][0]["metadata"]["retrieval_score_type"] == "rrf"


def test_bad_candidate_cutoff_fails_before_embedding() -> None:
    provider = Mock()
    with pytest.raises(ValueError, match="candidate_k"):
        run_ablations(load_dataset(DEFAULT_DATASET), provider, top_k=5, candidate_k=2)
    provider.embed_documents.assert_not_called()
