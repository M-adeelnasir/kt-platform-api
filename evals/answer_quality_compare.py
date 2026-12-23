"""Compare response-contract reliability under fixed evidence/model/inference controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TypedDict

from pydantic import ValidationError

from ai.rag import _AnswerPayload
from evals.answer_quality import AnswerCase, AnswerRun, fingerprint

CONTROLS = (
    "model",
    "digest",
    "temperature",
    "num_ctx",
    "top_k",
    "max_output_tokens",
    "timeout_seconds",
)


class Diagnostics(TypedDict):
    attempted: bool
    error: str | None
    raw_schema_valid: bool | None
    model_declared_abstention: bool | None
    answered: bool
    abstained: bool | None
    elapsed_ms: float


class ComparedRow(TypedDict):
    question_id: str
    baseline: Diagnostics
    candidate: Diagnostics


def diagnostics(case: AnswerCase) -> Diagnostics:
    valid = None
    declared_abstention = None
    if case.raw_generation is not None:
        try:
            parsed = _AnswerPayload.model_validate_json(case.raw_generation.text)
            valid, declared_abstention = True, parsed.abstained
        except ValidationError:
            valid = False
    return {
        "attempted": case.attempted,
        "error": case.error,
        "raw_schema_valid": valid,
        "model_declared_abstention": declared_abstention,
        "answered": case.answer is not None and not case.answer.abstained,
        "abstained": case.answer.abstained if case.answer is not None else None,
        "elapsed_ms": case.elapsed_ms,
    }


class SummaryStats(TypedDict):
    cases: int
    attempted: int
    errors: int
    raw_generations: int
    schema_valid: int
    schema_valid_rate: float | None
    answered: int
    abstained: int


class ComparisonReport(TypedDict):
    contract_version: str
    baseline_sha256: str
    candidate_sha256: str
    controls: dict[str, str | int | float | bool | None]
    question_ids: list[str]
    summaries: dict[str, SummaryStats]
    rows: list[ComparedRow]
    limits: list[str]


def compare(baseline: AnswerRun, candidate: AnswerRun) -> ComparisonReport:
    if (baseline.dataset_sha256, baseline.snapshot_sha256) != (
        candidate.dataset_sha256,
        candidate.snapshot_sha256,
    ):
        raise ValueError("different frozen evaluation datasets")
    if baseline.generation.get(
        "structured_output_requested", False
    ) or not candidate.generation.get("structured_output_requested", False):
        raise ValueError("comparison requires JSON baseline and schema candidate")
    for key in CONTROLS:
        if key not in baseline.generation or baseline.generation[key] != candidate.generation.get(
            key
        ):
            raise ValueError("changed inference control: " + key)
    originals = {c.question_id: c for c in baseline.cases}
    rows: list[ComparedRow] = []
    for case in candidate.cases:
        original = originals.get(case.question_id)
        if original is None:
            raise ValueError("candidate question is absent from baseline")
        if any(
            getattr(original, k) != getattr(case, k)
            for k in ("question", "answerable", "expected_claims", "evidence")
        ):
            raise ValueError("changed question, source labels, or exact retrieved evidence")
        rows.append(
            {
                "question_id": case.question_id,
                "baseline": diagnostics(original),
                "candidate": diagnostics(case),
            }
        )
    summaries: dict[str, SummaryStats] = {}
    for name in ("baseline", "candidate"):
        observed = [row["baseline"] if name == "baseline" else row["candidate"] for row in rows]
        raw = [r for r in observed if r["raw_schema_valid"] is not None]
        summaries[name] = {
            "cases": len(observed),
            "attempted": sum(bool(r["attempted"]) for r in observed),
            "errors": sum(r["error"] is not None for r in observed),
            "raw_generations": len(raw),
            "schema_valid": sum(r["raw_schema_valid"] is True for r in raw),
            "schema_valid_rate": sum(r["raw_schema_valid"] is True for r in raw) / len(raw)
            if raw
            else None,
            "answered": sum(bool(r["answered"]) for r in observed),
            "abstained": sum(r["abstained"] is True for r in observed),
        }
    return {
        "contract_version": "kt-answer-contract-comparison-v1",
        "baseline_sha256": fingerprint(baseline),
        "candidate_sha256": fingerprint(candidate),
        "controls": {k: baseline.generation[k] for k in CONTROLS},
        "question_ids": [r["question_id"] for r in rows],
        "summaries": summaries,
        "rows": rows,
        "limits": [
            "development response-format diagnostic; not an independent quality estimate",
            "schema-valid text and citation IDs do not establish factual/evidence support",
            "semantic review and production promotion remain separate decisions",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = compare(
        AnswerRun.model_validate_json(args.baseline.read_bytes()),
        AnswerRun.model_validate_json(args.candidate.read_bytes()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summaries"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
