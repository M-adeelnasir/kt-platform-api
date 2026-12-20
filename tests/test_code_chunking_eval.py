"""Boundary-independent evidence coverage and development-only evaluation controls."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from evals.code_chunking import main, representations, run_code_eval, span_coverage
from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import Passage, build_passages, load_dataset
from evals.embedding_models import PROFILES


def test_span_union_requires_complete_evidence_and_does_not_count_duplicates() -> None:
    dataset = load_dataset(DEFAULT_DATASET)
    question = next(
        q
        for q in dataset.questions
        if q.split == "dev" and len([j for j in q.judgments if j.grade > 0]) == 1
    )
    judgment = next(j for j in question.judgments if j.grade > 0)
    source = next(s for s in dataset.sources if s.path == judgment.path)
    lines = source.text.splitlines(keepends=True)
    lo = sum(len(line) for line in lines[: judgment.start_line - 1])
    hi = sum(len(line) for line in lines[: judgment.end_line])
    middle = next(i for i in range((lo + hi) // 2, hi) if not source.text[i].isspace())

    def passage(name: str, start: int, end: int) -> Passage:
        return Passage(
            passage_id=name,
            path=source.path,
            start_line=1,
            end_line=1,
            start_char=start,
            end_char=end,
            text=source.text[start:end],
        )

    left, right = passage("left", lo, middle), passage("right", middle, hi)
    assert span_coverage(question, [left], dataset) == 0
    assert span_coverage(question, [left, left], dataset) == 0
    assert span_coverage(question, [left, right], dataset) == 1
    assert span_coverage(question, [left, passage("gap", middle + 1, hi)], dataset) == 0
    unanswerable = next(q for q in dataset.questions if q.split == "dev" and not q.answerable)
    assert span_coverage(unanswerable, [left], dataset) is None


class RecordingEmbedder:
    dim = 2

    def __init__(self) -> None:
        self.documents: list[str] = []
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [[1.0, float(len(t) % 17 + 1)] for t in texts]

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [1.0, 0.0]


def test_comparison_preserves_source_labels_and_runs_only_development_queries() -> None:
    dataset = load_dataset(DEFAULT_DATASET)
    original_labels = dataset.model_dump_json()
    variants = representations(dataset)
    assert variants["legacy_words"][0] == build_passages(dataset)
    sources = {s.path: s.text for s in dataset.sources}
    for name in ("raw_lines", "python_ast"):
        for passage in variants[name][0]:
            assert passage.text == sources[passage.path][passage.start_char : passage.end_char]
    provider = RecordingEmbedder()
    result = run_code_eval(dataset, provider)
    assert len(provider.documents) == len(set(provider.documents))
    assert len(provider.queries) == 72
    assert set(provider.queries) == {q.question for q in dataset.questions if q.split == "dev"}
    assert dataset.model_dump_json() == original_labels
    payload = json.loads(json.dumps(result))
    for method in payload["methods"].values():
        assert method["summary"]["scored_questions"] == 20
        assert method["summary"]["questions"] == 24
        for context in method["contexts"].values():
            assert all(
                row["bytes"] <= 16384 and row["children"] <= 12 for row in context["results"]
            )


def test_cli_export_keeps_file_metrics_separate_from_passage_ndcg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = RecordingEmbedder()
    profile = Mock(model="stub", dimensions=2, document_prefix="doc: ", query_prefix="query: ")
    profile.build.return_value = provider
    monkeypatch.setitem(PROFILES, "nomic", profile)
    monkeypatch.setattr("evals.code_chunking._digest", Mock(return_value="pinned"))
    output = tmp_path / "code.json"
    assert main(["--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["split"] == "dev"
    assert "not passage nDCG" in report["coarse_file_metric_scope"]
    assert set(report["methods"]) == {"legacy_words", "raw_lines", "python_ast"}
    assert "text" not in report["methods"]["python_ast"]["results"][0]["ranked_passages"][0]
