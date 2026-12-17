"""Reject mixed experiments and preserve query-paired wins and regressions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.compare_models import Metrics, ModelRun, QueryScore, compare_runs, main


def run(model: str, scores: tuple[float, float]) -> ModelRun:
    return ModelRun(
        schema_version=1,
        dataset_sha256="dataset",
        snapshot_sha256="snapshot",
        implementation_sha256="code",
        split="dev",
        top_k=5,
        chunker={"name": "window", "words": 450, "overlap": 68},
        retriever="dense",
        judgment_policy="full span",
        embedding_truncate=False,
        embed_model=model,
        embed_model_digest=model,
        embed_dim=2,
        summary={},
        results=[
            QueryScore(
                question_id=f"q{i}",
                question=f"question{i}",
                category="behavior",
                answerable=True,
                metrics=Metrics(recall=score, reciprocal_rank=score, ndcg=score),
                evidence_coverage=score,
            )
            for i, score in enumerate(scores)
        ],
    )


def test_paired_deltas_include_improvements_and_regressions() -> None:
    result = compare_runs(run("baseline", (1.0, 0.0)), run("candidate", (0.5, 1.0)))
    metrics = result["paired_metrics"]
    assert isinstance(metrics, dict)
    assert metrics["passage_ndcg_at_k"] == {
        "scored_pairs": 2,
        "mean_candidate_minus_baseline": 0.25,
        "wins": 1,
        "losses": 1,
        "ties": 0,
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("dataset_sha256", "other"),
        ("snapshot_sha256", "other"),
        ("implementation_sha256", "other"),
        ("split", "test"),
        ("top_k", 8),
        ("chunker", {"name": "other"}),
        ("retriever", "hybrid"),
        ("judgment_policy", "overlap"),
    ],
)
def test_incompatible_controls_rejected(key: str, value: object) -> None:
    baseline = run("baseline", (1.0, 0.0))
    raw = run("candidate", (1.0, 1.0)).model_dump()
    raw[key] = value
    with pytest.raises(ValueError, match="experimental controls"):
        compare_runs(baseline, ModelRun.model_validate(raw))


def test_missing_or_duplicate_queries_cannot_change_comparison_denominator() -> None:
    baseline, candidate = run("baseline", (1.0, 0.0)), run("candidate", (1.0, 1.0))
    with pytest.raises(ValueError, match="same question IDs"):
        compare_runs(baseline, candidate.model_copy(update={"results": candidate.results[:1]}))
    with pytest.raises(ValueError, match="duplicate"):
        compare_runs(baseline, candidate.model_copy(update={"results": [candidate.results[0]] * 2}))


def test_same_model_artifact_is_not_an_alternative_model() -> None:
    baseline = run("baseline", (1.0, 0.0))
    with pytest.raises(ValueError, match="different model artifacts"):
        compare_runs(baseline, baseline)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.5, 1.5])
def test_invalid_metric_values_rejected(value: float) -> None:
    with pytest.raises(ValidationError):
        Metrics(recall=value, reciprocal_rank=1.0, ndcg=1.0)


def test_comparison_cli_writes_readable_paired_results(tmp_path: Path) -> None:
    left, right, output = [
        tmp_path / name for name in ("left.json", "right.json", "comparison.json")
    ]
    left.write_text(run("baseline", (1.0, 0.0)).model_dump_json(), encoding="utf-8")
    right.write_text(run("candidate", (0.5, 1.0)).model_dump_json(), encoding="utf-8")
    assert main([str(left), str(right), "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["candidate"]["model"] == "candidate"
    assert len(report["per_question_deltas"]) == 2
