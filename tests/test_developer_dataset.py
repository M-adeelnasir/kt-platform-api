"""Source identity, evidence integrity, split leakage, and passage scoring checks."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from ai.chunking import chunk_text
from evals.developer import DEFAULT_DATASET, main, run_developer_eval, score_question, summarize
from evals.developer_dataset import (
    DeveloperDataset,
    Passage,
    SourceFile,
    SpanJudgment,
    build_passages,
    covers,
    load_dataset,
    passage_judgments,
    sha256,
)


@pytest.fixture(scope="module")
def dataset() -> DeveloperDataset:
    return load_dataset(DEFAULT_DATASET)


def test_frozen_dataset_has_30_source_checked_questions_and_reserved_groups(
    dataset: DeveloperDataset,
) -> None:
    assert len(dataset.questions) == 30
    assert Counter(q.split for q in dataset.questions) == {"dev": 24, "test": 6}
    assert sum(not q.answerable for q in dataset.questions) == 5
    assert dataset.review_status == "agent_checked_human_review_pending"
    dev = {q.group for q in dataset.questions if q.split == "dev"}
    test = {q.group for q in dataset.questions if q.split == "test"}
    assert dev.isdisjoint(test)
    assert len(build_passages(dataset)) > 20  # k=5 must not return the entire corpus.


def test_offline_passages_match_live_word_window_text(dataset: DeveloperDataset) -> None:
    passages = build_passages(dataset)
    for source in dataset.sources:
        actual = [p.text for p in passages if p.path == source.path]
        assert actual == [p.text for p in chunk_text(source.text)]
    assert passages == build_passages(dataset)
    assert len({p.passage_id for p in passages}) == len(passages)


def test_changed_source_text_is_rejected(dataset: DeveloperDataset) -> None:
    raw = dataset.model_dump()
    raw["sources"][0]["text"] += "\n# tampered"
    with pytest.raises(ValidationError, match="source hash mismatch"):
        DeveloperDataset.model_validate(raw)


def test_changed_hash_without_new_snapshot_is_rejected(dataset: DeveloperDataset) -> None:
    raw = dataset.model_dump()
    raw["sources"][0]["text"] += "\n# changed"
    raw["sources"][0]["sha256"] = sha256(raw["sources"][0]["text"])
    with pytest.raises(ValidationError, match="snapshot hash mismatch"):
        DeveloperDataset.model_validate(raw)


@pytest.mark.parametrize("mutation", ["quote", "bounds", "source", "duplicate", "grade"])
def test_invalid_evidence_rejected(dataset: DeveloperDataset, mutation: str) -> None:
    raw = dataset.model_dump()
    judgment = raw["questions"][0]["judgments"][0]
    if mutation == "quote":
        judgment["quote"] = "unsupported assertion"
    elif mutation == "bounds":
        judgment["end_line"] = 999999
    elif mutation == "source":
        judgment["path"] = "missing.py"
    elif mutation == "duplicate":
        raw["questions"][0]["judgments"].append(judgment.copy())
    else:
        judgment["grade"] = True
    with pytest.raises(ValidationError):
        DeveloperDataset.model_validate(raw)


def test_group_leakage_rejected(dataset: DeveloperDataset) -> None:
    raw = dataset.model_dump()
    raw["questions"][0]["split"] = "test"
    with pytest.raises(ValidationError, match="group leaks"):
        DeveloperDataset.model_validate(raw)


def test_shared_positive_passage_rejected_even_with_different_group(
    dataset: DeveloperDataset,
) -> None:
    raw = dataset.model_dump()
    raw["questions"][0]["split"] = "test"
    raw["questions"][0]["group"] = "artificially_different_group"
    with pytest.raises(ValidationError, match="passages leak"):
        DeveloperDataset.model_validate(raw)


@pytest.mark.parametrize("path", ["../secret.py", "/secret.py", "C:/secret.py", "a\\b.py", ".env"])
def test_source_paths_are_canonical_code_paths(path: str) -> None:
    with pytest.raises(ValidationError, match="repository-relative"):
        SourceFile(path=path, text="x", sha256=sha256("x"))


def test_unanswerable_cannot_have_positive_labels(dataset: DeveloperDataset) -> None:
    raw = dataset.model_dump()
    raw["questions"][0]["answerable"] = False
    raw["questions"][0]["category"] = "unanswerable"
    with pytest.raises(ValidationError, match="positive evidence"):
        DeveloperDataset.model_validate(raw)


def test_full_span_containment_and_offsets_are_required() -> None:
    text = "first line\n  answer = 42\nlast line\n"
    source = SourceFile(path="a.py", text=text, sha256=sha256(text))
    span = SpanJudgment(
        path="a.py",
        start_line=2,
        end_line=2,
        quote="  answer = 42",
        grade=2,
        rationale="The assignment gives the value.",
    )
    passage = Passage(
        passage_id="a",
        path="a.py",
        start_line=1,
        end_line=3,
        start_char=0,
        end_char=len(text),
        text=text,
    )
    assert covers(passage, span, source)
    assert not covers(passage.model_copy(update={"end_char": 15}), span, source)
    assert not covers(passage.model_copy(update={"path": "b.py"}), span, source)


class ZeroInformationEmbedder:
    dim = 2

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0, 0.0]


def test_default_runner_never_queries_reserved_test_questions(dataset: DeveloperDataset) -> None:
    provider = ZeroInformationEmbedder()
    results, count, _ = run_developer_eval(dataset, embedder=provider)
    assert {r.question_id for r in results} == {
        q.question_id for q in dataset.questions if q.split == "dev"
    }
    assert provider.queries == [q.question for q in dataset.questions if q.split == "dev"]
    assert count > 20
    assert summarize(results)["unanswerable_excluded"] == 4
    assert summarize(results)["scored_questions"] == 20


def test_exact_evidence_ranked_first_scores_as_expected(dataset: DeveloperDataset) -> None:
    question = dataset.questions[0]
    passages = build_passages(dataset)
    labels = passage_judgments(question, passages, dataset.sources)
    positive = next(p for p in passages if labels.get(p.passage_id, 0) > 0)
    result = score_question(question, [positive], passages, dataset, top_k=1, retrieval_ms=1.0)
    assert result.metrics.reciprocal_rank == result.metrics.ndcg == 1.0
    assert result.evidence_coverage == 1.0


def test_offline_validation_does_not_contact_model(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Mock(side_effect=AssertionError("offline validation must not call Ollama"))
    monkeypatch.setattr("evals.developer._digest", provider)
    monkeypatch.setattr("evals.developer.get_embedder", provider)
    assert main(["--validate-only"]) == 0
    provider.assert_not_called()


def test_corrupt_dataset_fails_before_model_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{}", encoding="utf-8")
    provider = Mock(side_effect=AssertionError("must validate first"))
    monkeypatch.setattr("evals.developer._digest", provider)
    assert main(["--dataset", str(path)]) == 2
    provider.assert_not_called()


def test_cli_saves_json_with_passage_provenance_and_only_dev_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = ZeroInformationEmbedder()
    monkeypatch.setattr("evals.developer.get_embedder", lambda: provider)
    monkeypatch.setattr("evals.developer._digest", Mock(return_value="a" * 64))
    monkeypatch.setattr("evals.developer._git_output", Mock(return_value="test-revision"))
    output = tmp_path / "report.json"
    assert main(["--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["split"] == "dev"
    assert len(payload["results"]) == 24
    first_passage = payload["results"][0]["ranked_passages"][0]
    assert first_passage["path"].endswith(".py")
    assert "@" in first_passage["passage_id"]
    assert first_passage["start_char"] < first_passage["end_char"]
    assert first_passage["text"]
    assert payload["summary"]["scored_questions"] == 20
