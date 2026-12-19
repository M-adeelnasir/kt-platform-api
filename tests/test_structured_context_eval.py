"""One fixed dense index, development-only queries, and equal-budget context ablations."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import build_passages, load_dataset
from evals.embedding_models import PROFILES
from evals.hybrid import run_ablations
from evals.structured_context import main, run_context_eval


class RecordingEmbedder:
    def __init__(self) -> None:
        self.documents: list[str] = []
        self.queries: list[str] = []

    @property
    def dim(self) -> int:
        return 2

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [[1.0, float(len(t) % 17 + 1)] for t in texts]

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [1.0, 0.0]


def test_raw_ranking_matches_existing_pipeline_and_contexts_respect_equal_budgets() -> None:
    dataset = load_dataset(DEFAULT_DATASET)
    provider = RecordingEmbedder()
    actual = run_context_eval(dataset, provider, max_bytes=8000, max_chunks=6)
    expected = run_ablations(dataset, RecordingEmbedder())
    assert [r.ranked_passages for r in actual.retrieval["raw"]] == [
        r.ranked_passages for r in expected.methods["hybrid"]
    ]
    corpus = build_passages(dataset)
    assert provider.documents == [p.text for p in corpus]  # once, without any injected header
    assert len(provider.queries) == 48
    assert set(provider.queries) == {q.question for q in dataset.questions if q.split == "dev"}
    valid_ids = {p.passage_id for p in corpus}
    for variant, rows in actual.contexts.items():
        for row in rows:
            assert isinstance(row["rendered_bytes"], int) and row["rendered_bytes"] <= 8000
            assert isinstance(row["children"], int) and row["children"] <= 6
            assert isinstance(row["selected_ids"], list)
            assert set(row["selected_ids"]) <= valid_ids
            if not variant.endswith("_parent"):
                assert row["parents_added"] == 0
    assert [r["anchor_ids"] for r in actual.contexts["raw"]] == [
        r["anchor_ids"] for r in actual.contexts["raw_parent"]
    ]


def test_cli_exports_rank_metrics_separately_from_context_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = RecordingEmbedder()
    profile = Mock(model="stub", dimensions=2, document_prefix="doc: ", query_prefix="query: ")
    profile.build.return_value = provider
    monkeypatch.setitem(PROFILES, "nomic", profile)
    monkeypatch.setattr("evals.structured_context._digest", Mock(return_value="stub-digest"))
    output = tmp_path / "contexts.json"
    assert main(["--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["split"] == "dev"
    assert set(report["retrieval"]) == {"raw", "headers"}
    assert set(report["contexts"]) == {"raw", "headers", "raw_parent", "headers_parent"}
    assert report["retrieval"]["raw"]["summary_at_k"]["scored_questions"] == 20
    assert report["contexts"]["raw_parent"]["summary"]["questions"] == 24
    assert "text" not in report["retrieval"]["raw"]["results"][0]["ranked_passages"][0]
    assert "context_evidence_coverage" in report["contexts"]["headers_parent"]["results"][0]


def test_bad_budgets_are_rejected_before_embedding() -> None:
    provider = RecordingEmbedder()
    with pytest.raises(ValueError):
        run_context_eval(load_dataset(DEFAULT_DATASET), provider, top_k=5, candidate_k=2)
    assert provider.documents == []
