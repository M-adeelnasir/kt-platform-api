"""Capture full generated answers, export review packets, and score independent judgments.

python -m evals.answer_quality capture --output run.json --review-template review.json
python -m evals.answer_quality score --run run.json --review review.json --output metrics.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.embedder import Embedder
from ai.lexical import BM25Index, LexicalRecord
from ai.providers import get_embedder
from ai.rag import TOP_K, ContextChunk, generate_grounded_answer
from ai.retrieval import retrieve_candidates
from ai.token_budget import ANSWER_TOKENS
from ai.types import GroundedAnswer, LLMResult, VerificationStatus
from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import DeveloperDataset, build_passages, load_dataset, sha256
from evals.snapshot_smoke import implementation_hash
from vector.client import InMemoryVectorStore, VectorRecord


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(Strict):
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    text: str


class AnswerCase(Strict):
    question_id: str
    question: str
    answerable: bool
    expected_claims: list[str]
    evidence: list[Evidence]
    answer: GroundedAnswer | None
    error: str | None = None
    attempted: bool = True
    raw_generation: LLMResult | None = None
    elapsed_ms: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_outcome(self) -> AnswerCase:
        if (self.answer is None) != (self.error is not None):
            raise ValueError("a case must contain an answer or an explicit failure")
        if not self.attempted and self.error != "NotAttemptedAfterFailureBudget":
            raise ValueError("unattempted cases require an explicit failure-budget marker")
        return self


class AnswerRun(Strict):
    contract_version: Literal["kt-answer-quality-v1"] = "kt-answer-quality-v1"
    created_at: str
    dataset_sha256: str
    snapshot_sha256: str
    implementation_sha256: str
    split: Literal["dev"] = "dev"
    label_status: Literal["independent_review_pending"] = "independent_review_pending"
    retrieval_mode: Literal["lexical", "hybrid"] = "lexical"
    generation: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    cases: list[AnswerCase] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_cases(self) -> AnswerRun:
        if len({c.question_id for c in self.cases}) != len(self.cases):
            raise ValueError("duplicate answer cases")
        return self


def fingerprint(value: BaseModel) -> str:
    return sha256(json.dumps(value.model_dump(mode="json"), sort_keys=True, ensure_ascii=False))


class LinkReview(Strict):
    chunk_id: str
    status: VerificationStatus


class ClaimReview(Strict):
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    links: list[LinkReview]
    covered_expected_claims: list[int] = Field(default_factory=list)


class CaseReview(Strict):
    question_id: str
    answer_sha256: str
    claims: list[ClaimReview]
    rationale: str = Field(min_length=1)


class AnswerReview(Strict):
    contract_version: Literal["kt-answer-review-v1"] = "kt-answer-review-v1"
    run_sha256: str
    reviewer: str = Field(min_length=1)
    reviewer_kind: Literal["human", "agent"]
    cases: list[CaseReview]


def capture(
    dataset: DeveloperDataset,
    *,
    generator: Callable[[str, list[ContextChunk]], GroundedAnswer] = generate_grounded_answer,
    top_k: int = 5,
    progress: Callable[[str], None] | None = None,
    raw_result: Callable[[], LLMResult | None] | None = None,
    max_consecutive_failures: int = 3,
    question_ids: set[str] | None = None,
    embedder: Embedder | None = None,
) -> AnswerRun:
    """Retrieve as the product does: hybrid with an embedder, lexical without one."""
    if not 1 <= top_k <= 10:
        raise ValueError("answer evaluation top_k must be between 1 and 10")
    if not 0 <= max_consecutive_failures <= 24:
        raise ValueError("failure budget must be between 0 and 24; zero disables early stopping")
    passages = build_passages(dataset)
    by_id = {p.passage_id: p for p in passages}
    index = BM25Index("answers", [LexicalRecord(p.passage_id, p.text, {}) for p in passages])
    store = None
    if embedder is not None:
        store = InMemoryVectorStore()
        for start in range(0, len(passages), 16):
            batch = passages[start : start + 16]
            vectors = embedder.embed_documents([p.text for p in batch])
            store.upsert(
                "answers",
                [VectorRecord(p.passage_id, v, {}) for p, v in zip(batch, vectors, strict=True)],
            )
    mode: Literal["lexical", "hybrid"] = "hybrid" if embedder is not None else "lexical"
    rows = []
    failures = 0
    questions = [q for q in dataset.questions if q.split == "dev"]
    if question_ids is not None:
        if not question_ids or not question_ids <= {q.question_id for q in questions}:
            raise ValueError("question IDs must be a nonempty development-only selection")
        questions = [q for q in questions if q.question_id in question_ids]
    for question in questions:
        if progress is not None:
            progress(question.question_id)
        started = perf_counter()
        ranked = retrieve_candidates(
            question.question,
            embedder=embedder,
            store=store,
            namespace="answers",
            top_k=top_k,
            mode=mode,
            lexical_index=index,
        )
        evidence = [
            Evidence(
                chunk_id=m.id,
                path=by_id[m.id].path,
                start_line=by_id[m.id].start_line,
                end_line=by_id[m.id].end_line,
                text=by_id[m.id].text,
            )
            for m in ranked
        ]
        context = [
            ContextChunk(chunk_id=e.chunk_id, document_id=e.path, text=e.text, title=e.path)
            for e in evidence
        ]
        answer, error = None, None
        attempted = not max_consecutive_failures or failures < max_consecutive_failures
        if attempted:
            try:
                answer = generator(question.question, context)
                failures = 0
            except Exception as exc:
                # Dependency failures are never converted into successful abstention.
                error = type(exc).__name__
                failures += 1
        else:
            error = "NotAttemptedAfterFailureBudget"
        rows.append(
            AnswerCase(
                question_id=question.question_id,
                question=question.question,
                answerable=question.answerable,
                expected_claims=question.expected_claims,
                evidence=evidence,
                answer=answer,
                error=error,
                attempted=bool(attempted),
                raw_generation=raw_result() if attempted and raw_result is not None else None,
                elapsed_ms=(perf_counter() - started) * 1000,
            )
        )
    return AnswerRun(
        created_at=datetime.now(UTC).isoformat(),
        dataset_sha256=fingerprint(dataset),
        snapshot_sha256=dataset.snapshot_sha256,
        implementation_sha256=implementation_hash(Path(__file__).resolve().parents[1]),
        retrieval_mode=mode,
        cases=rows,
    )


def review_template(run: AnswerRun) -> dict[str, object]:
    return {
        "contract_version": "kt-answer-review-v1",
        "run_sha256": fingerprint(run),
        "reviewer": "",
        "reviewer_kind": "human",
        "cases": [
            {
                "question_id": c.question_id,
                "answer_sha256": fingerprint(c.answer) if c.answer else "",
                "claims": [],
                "rationale": "",
            }
            for c in run.cases
            if c.answer is not None
        ],
    }


def score(run: AnswerRun, review: AnswerReview) -> dict[str, object]:
    if review.run_sha256 != fingerprint(run):
        raise ValueError("review belongs to a different run")
    by_id = {c.question_id: c for c in run.cases}
    reviews = {c.question_id: c for c in review.cases}
    if len(reviews) != len(review.cases) or set(reviews) != {
        c.question_id for c in run.cases if c.answer is not None
    }:
        raise ValueError("review must cover each generated answer exactly once")
    links = supported_links = claims = supported_claims = expected_total = expected_covered = 0
    rows = []
    for qid, judged in reviews.items():
        case = by_id[qid]
        answer = case.answer
        assert answer is not None
        if judged.answer_sha256 != fingerprint(answer):
            raise ValueError("review answer fingerprint mismatch")
        cited = {c.chunk_id for c in answer.citations}
        evidence = {e.chunk_id for e in case.evidence}
        paths = {e.chunk_id: e.path for e in case.evidence}
        if (
            not cited <= evidence
            or len(cited) != len(answer.citations)
            or any(paths.get(c.chunk_id) != c.document_id for c in answer.citations)
        ):
            raise ValueError("answer contains invalid or duplicate citations")
        if answer.abstained and (judged.claims or answer.citations or answer.claims):
            raise ValueError("abstained answer cannot contain reviewed claims or citations")
        cursor = 0
        used: set[str] = set()
        covered: set[int] = set()
        case_supported = 0
        for claim in judged.claims:
            if (
                not cursor <= claim.start_char < claim.end_char <= len(answer.answer)
                or answer.answer[cursor : claim.start_char].strip()
                or not answer.answer[claim.start_char : claim.end_char].strip()
            ):
                raise ValueError("claim spans must partition all non-whitespace answer text")
            cursor = claim.end_char
            ids = [link.chunk_id for link in claim.links]
            if len(set(ids)) != len(ids) or not set(ids) <= cited:
                raise ValueError("review links must be unique actual answer citations")
            if len(set(claim.covered_expected_claims)) != len(claim.covered_expected_claims) or any(
                type(i) is not int or not 0 <= i < len(case.expected_claims)
                for i in claim.covered_expected_claims
            ):
                raise ValueError("invalid expected-claim coverage indices")
            supported = bool(ids) and all(link.status == "supported" for link in claim.links)
            if claim.covered_expected_claims and not supported:
                raise ValueError("unsupported claims cannot contribute expected-claim coverage")
            used.update(ids)
            covered.update(claim.covered_expected_claims)
            links += len(ids)
            supported_links += sum(link.status == "supported" for link in claim.links)
            claims += 1
            supported_claims += supported
            case_supported += supported
        if not answer.abstained and (
            not judged.claims or answer.answer[cursor:].strip() or used != cited
        ):
            raise ValueError("every answered claim and citation must be reviewed")
        expected_total += len(case.expected_claims)
        expected_covered += len(covered)
        rows.append(
            {
                "question_id": qid,
                "claims": len(judged.claims),
                "supported_claims": case_supported,
                "expected_claims_covered": len(covered),
            }
        )
    answered = [c for c in run.cases if c.answer is not None and not c.answer.abstained]
    abstained = [c for c in run.cases if c.answer is not None and c.answer.abstained]
    actual_unanswerable = sum(not c.answerable for c in run.cases)
    correct_abstentions = sum(not c.answerable for c in abstained)
    # Include expected claims from failed cases in completeness denominators.
    expected_total += sum(len(c.expected_claims) for c in run.cases if c.answer is None)
    return {
        "contract_version": "kt-answer-quality-metrics-v1",
        "run_sha256": fingerprint(run),
        "reviewer": review.reviewer,
        "reviewer_kind": review.reviewer_kind,
        "independent_human_review_attested": review.reviewer_kind == "human",
        "dataset_labels_independently_reviewed": False,
        "questions": len(run.cases),
        "attempted_questions": sum(c.attempted for c in run.cases),
        "not_attempted": sum(not c.attempted for c in run.cases),
        "failures": sum(c.attempted and c.error is not None for c in run.cases),
        "answered": len(answered),
        "abstained": len(abstained),
        "claims": claims,
        "citation_links": links,
        "supported_citation_links": supported_links,
        "supported_citation_precision": supported_links / links if links else None,
        "supported_claim_coverage": expected_covered / expected_total if expected_total else None,
        "unsupported_claim_rate": (claims - supported_claims) / claims if claims else None,
        "abstention_precision": correct_abstentions / len(abstained) if abstained else None,
        "abstention_recall": correct_abstentions / actual_unanswerable
        if actual_unanswerable
        else None,
        "false_answers_on_unanswerable": sum(not c.answerable for c in answered),
        "per_question": rows,
        "limits": [
            "span atomicity and support are reviewer judgments",
            f"development-only {run.retrieval_mode} run; no reserved test questions used",
            "model verdicts are not independent gold labels or code execution proof",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("capture")
    record.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--review-template", type=Path, required=True)
    record.add_argument("--top-k", type=int, default=TOP_K)
    record.add_argument("--retrieval", choices=["hybrid", "lexical"], default="hybrid")
    record.add_argument("--question-id", action="append")
    record.add_argument("--structured-output", action="store_true")
    record.add_argument(
        "--model", help="evaluation override; production configuration is unchanged"
    )
    record.add_argument("--max-output-tokens", type=int, default=ANSWER_TOKENS)
    record.add_argument("--timeout-seconds", type=float, default=600)
    record.add_argument("--max-consecutive-failures", type=int, default=3)
    judge = commands.add_parser("score")
    judge.add_argument("--run", type=Path, required=True)
    judge.add_argument("--review", type=Path, required=True)
    judge.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "capture":
        from unittest.mock import patch

        from ai.llm import OllamaLLMProvider
        from config import get_settings
        from evals.recording import RecordingLLM
        from evals.retrieval import _digest

        settings = get_settings()
        model_name = args.model or settings.llm_model
        if settings.verification_enabled:
            parser.error("this code-answer baseline requires VERIFICATION_ENABLED=false")
        before = implementation_hash(Path(__file__).resolve().parents[1])
        digest = _digest(settings.ollama_base_url, model_name)
        provider = OllamaLLMProvider(
            settings.ollama_base_url,
            model_name,
            settings.llm_num_ctx,
            max_output_tokens=args.max_output_tokens,
            timeout_seconds=args.timeout_seconds,
        )
        recorder = RecordingLLM(provider)

        def recorded_generator(question: str, context: list[ContextChunk]) -> GroundedAnswer:
            recorder.last = None
            return generate_grounded_answer(question, context)

        run_settings = settings.model_copy(
            update={"structured_output_enabled": args.structured_output}
        )
        with (
            patch("ai.rag.get_llm", return_value=recorder),
            patch("ai.rag.get_settings", return_value=run_settings),
        ):
            run = capture(
                load_dataset(args.dataset),
                generator=recorded_generator,
                top_k=args.top_k,
                progress=lambda qid: print(f"Answer evaluation: {qid}", flush=True),
                raw_result=lambda: recorder.last,
                max_consecutive_failures=args.max_consecutive_failures,
                question_ids=set(args.question_id) if args.question_id else None,
                embedder=get_embedder() if args.retrieval == "hybrid" else None,
            )
        if before != implementation_hash(Path(__file__).resolve().parents[1]) or digest != _digest(
            settings.ollama_base_url, model_name
        ):
            raise ValueError("implementation or generation model changed during capture")
        run.generation = {
            "model": model_name,
            "digest": digest,
            "temperature": 0.0,
            "num_ctx": settings.llm_num_ctx,
            "verification_enabled": False,
            "structured_output_requested": args.structured_output,
            "top_k": args.top_k,
            "max_output_tokens": args.max_output_tokens,
            "timeout_seconds": args.timeout_seconds,
            "max_consecutive_failures": args.max_consecutive_failures,
        }
        payload = run.model_dump(mode="json")
        args.review_template.parent.mkdir(parents=True, exist_ok=True)
        args.review_template.write_text(
            json.dumps(review_template(run), indent=2) + "\n", encoding="utf-8"
        )
    else:
        payload = score(
            AnswerRun.model_validate_json(args.run.read_bytes()),
            AnswerReview.model_validate_json(args.review.read_bytes()),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return int(any(c.error is not None for c in run.cases)) if args.command == "capture" else 0


if __name__ == "__main__":
    raise SystemExit(main())
