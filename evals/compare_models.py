"""Compare paired developer reports only when experimental controls match.

uv run python -m evals.compare_models baseline.json candidate.json --output comparison.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReportModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)


class Metrics(ReportModel):
    recall: float | None = Field(ge=0, le=1)
    reciprocal_rank: float | None = Field(ge=0, le=1)
    ndcg: float | None = Field(ge=0, le=1)


class QueryScore(ReportModel):
    question_id: str
    question: str
    category: str
    answerable: bool
    metrics: Metrics
    evidence_coverage: float | None = Field(ge=0, le=1)

    @model_validator(mode="after")
    def check_scoring(self) -> Self:
        values = (
            self.metrics.recall,
            self.metrics.reciprocal_rank,
            self.metrics.ndcg,
            self.evidence_coverage,
        )
        if any((v is not None) != self.answerable for v in values):
            raise ValueError("answerability and scored metrics disagree")
        return self


class ModelRun(ReportModel):
    schema_version: Literal[1]
    dataset_sha256: str
    snapshot_sha256: str
    implementation_sha256: str
    split: Literal["dev", "test"]
    top_k: int = Field(gt=0)
    chunker: dict[str, str | int]
    retriever: str
    judgment_policy: str
    embedding_truncate: Literal[False]
    embed_model: str
    embed_model_digest: str
    embed_dim: int = Field(gt=0)
    summary: dict[str, int | float | None]
    results: list[QueryScore] = Field(min_length=1)


def compare_runs(baseline: ModelRun, candidate: ModelRun) -> dict[str, object]:
    controls = (
        "dataset_sha256",
        "snapshot_sha256",
        "implementation_sha256",
        "split",
        "top_k",
        "chunker",
        "retriever",
        "judgment_policy",
        "embedding_truncate",
    )
    for key in controls:
        if getattr(baseline, key) != getattr(candidate, key):
            raise ValueError(f"reports have different experimental controls: {key}")
    if (baseline.embed_model, baseline.embed_model_digest) == (
        candidate.embed_model,
        candidate.embed_model_digest,
    ):
        raise ValueError("comparison needs two different model artifacts")
    original = {q.question_id: q for q in baseline.results}
    other = {q.question_id: q for q in candidate.results}
    if len(original) != len(baseline.results) or len(other) != len(candidate.results):
        raise ValueError("duplicate question IDs in report")
    if original.keys() != other.keys():
        raise ValueError("reports must contain the same question IDs")
    for key, query in original.items():
        peer = other[key]
        if (query.question, query.category, query.answerable) != (
            peer.question,
            peer.category,
            peer.answerable,
        ):
            raise ValueError(f"question metadata differs: {key}")
    selectors: dict[str, Callable[[QueryScore], float | None]] = {
        "passage_recall_at_k": lambda q: q.metrics.recall,
        "passage_mrr_at_k": lambda q: q.metrics.reciprocal_rank,
        "passage_ndcg_at_k": lambda q: q.metrics.ndcg,
        "evidence_coverage_at_k": lambda q: q.evidence_coverage,
    }
    paired: dict[str, dict[str, float | int | None]] = {}
    per_question: dict[str, dict[str, float]] = {}
    for name, select in selectors.items():
        deltas = {}
        for key in sorted(original):
            left, right = select(original[key]), select(other[key])
            if left is not None and right is not None:
                deltas[key] = right - left
                per_question.setdefault(key, {})[name] = right - left
        differences = list(deltas.values())
        paired[name] = {
            "scored_pairs": len(differences),
            "mean_candidate_minus_baseline": statistics.fmean(differences) if differences else None,
            "wins": sum(d > 0 and not math.isclose(d, 0, abs_tol=1e-12) for d in differences),
            "losses": sum(d < 0 and not math.isclose(d, 0, abs_tol=1e-12) for d in differences),
            "ties": sum(math.isclose(d, 0, abs_tol=1e-12) for d in differences),
        }
    return {
        "schema_version": 1,
        "dataset_sha256": baseline.dataset_sha256,
        "split": baseline.split,
        "top_k": baseline.top_k,
        "baseline": {
            "model": baseline.embed_model,
            "digest": baseline.embed_model_digest,
            "dimensions": baseline.embed_dim,
            "summary": baseline.summary,
        },
        "candidate": {
            "model": candidate.embed_model,
            "digest": candidate.embed_model_digest,
            "dimensions": candidate.embed_dim,
            "summary": candidate.summary,
        },
        "paired_metrics": paired,
        "per_question_deltas": per_question,
        "decision": "exploratory development evidence; no automatic production promotion",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = compare_runs(
            ModelRun.model_validate_json(args.baseline.read_text(encoding="utf-8")),
            ModelRun.model_validate_json(args.candidate.read_text(encoding="utf-8")),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        print(f"Model comparison failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result["paired_metrics"], indent=2))
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
