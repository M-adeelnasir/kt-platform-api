"""Hand-calculated full-answer metrics and mandatory complete, bound review coverage."""

from __future__ import annotations

import copy
from typing import cast

import pytest
from pydantic import ValidationError

from ai.types import Citation, GroundedAnswer
from evals.answer_quality import (
    AnswerCase,
    AnswerReview,
    AnswerRun,
    CaseReview,
    ClaimReview,
    Evidence,
    LinkReview,
    fingerprint,
    review_template,
    score,
)


def sample() -> tuple[AnswerRun, AnswerReview]:
    answer = GroundedAnswer(
        answer="Retries are five. Backups are daily.",
        citations=[
            Citation(chunk_id="a", document_id="policy.md"),
            Citation(chunk_id="b", document_id="policy.md"),
        ],
    )
    run = AnswerRun(
        created_at="2026-12-21",
        dataset_sha256="d",
        snapshot_sha256="s",
        implementation_sha256="i",
        cases=[
            AnswerCase(
                question_id="q1",
                question="Policy?",
                answerable=True,
                expected_claims=["five retries", "daily backups"],
                evidence=[
                    Evidence(
                        chunk_id=c,
                        path="policy.md",
                        start_line=1,
                        end_line=1,
                        text="Five retries; backups unknown.",
                    )
                    for c in ("a", "b")
                ],
                answer=answer,
                elapsed_ms=1,
            ),
            AnswerCase(
                question_id="q2",
                question="Unknown?",
                answerable=False,
                expected_claims=[],
                evidence=[],
                answer=GroundedAnswer(answer="Unknown", abstained=True),
                elapsed_ms=1,
            ),
        ],
    )
    review = AnswerReview(
        run_sha256=fingerprint(run),
        reviewer="test reviewer",
        reviewer_kind="agent",
        cases=[
            CaseReview(
                question_id="q1",
                answer_sha256=fingerprint(answer),
                rationale="test labels",
                claims=[
                    ClaimReview(
                        start_char=0,
                        end_char=17,
                        links=[LinkReview(chunk_id="a", status="supported")],
                        covered_expected_claims=[0],
                    ),
                    ClaimReview(
                        start_char=18,
                        end_char=len(answer.answer),
                        links=[LinkReview(chunk_id="b", status="insufficient")],
                    ),
                ],
            ),
            CaseReview(
                question_id="q2",
                answer_sha256=fingerprint(cast(GroundedAnswer, run.cases[1].answer)),
                rationale="scoped absence",
                claims=[],
            ),
        ],
    )
    return run, review


def test_full_answer_denominators_are_based_on_reviewed_support_not_citation_presence() -> None:
    run, review = sample()
    result = score(run, review)
    assert result["supported_citation_precision"] == 0.5
    assert result["supported_claim_coverage"] == 0.5
    assert result["unsupported_claim_rate"] == 0.5
    assert result["abstention_precision"] == result["abstention_recall"] == 1
    assert result["independent_human_review_attested"] is False
    assert result["dataset_labels_independently_reviewed"] is False


@pytest.mark.parametrize(
    "corruption",
    [
        "run",
        "answer",
        "missing_case",
        "duplicate_case",
        "unreviewed_text",
        "extra_link",
        "unsupported_coverage",
        "overlap",
        "unused_citation",
    ],
)
def test_review_rejects_stale_incomplete_and_inconsistent_judgments(corruption: str) -> None:
    run, review = sample()
    review = copy.deepcopy(review)
    case = review.cases[0]
    if corruption == "run":
        review.run_sha256 = "other"
    elif corruption == "answer":
        case.answer_sha256 = "other"
    elif corruption == "missing_case":
        review.cases.pop()
    elif corruption == "duplicate_case":
        review.cases.append(case)
    elif corruption == "unreviewed_text":
        case.claims.pop()
    elif corruption == "extra_link":
        case.claims[0].links.append(LinkReview(chunk_id="outside", status="supported"))
    elif corruption == "unsupported_coverage":
        case.claims[1].covered_expected_claims = [1]
    elif corruption == "overlap":
        case.claims[1].start_char = 1
    elif corruption == "unused_citation":
        case.claims[1].links = []
    with pytest.raises(ValueError):
        score(run, review)


def test_all_abstain_has_zero_coverage_and_no_invented_precision() -> None:
    run, _ = sample()
    for row in run.cases:
        row.answer = GroundedAnswer(answer="Unknown", abstained=True)
    template = review_template(run)
    template["reviewer"] = "test"
    template["reviewer_kind"] = "agent"
    for template_row in cast(list[dict[str, object]], template["cases"]):
        template_row["rationale"] = "test"
    result = score(run, AnswerReview.model_validate(template))
    assert result["supported_claim_coverage"] == 0
    assert result["supported_citation_precision"] is None
    assert result["unsupported_claim_rate"] is None
    assert result["abstention_precision"] == 0.5


def test_template_cannot_claim_completed_review() -> None:
    run, _ = sample()
    with pytest.raises(ValidationError):
        AnswerReview.model_validate(review_template(run))


def test_review_rejects_correct_chunk_with_forged_document_identity() -> None:
    run, review = sample()
    answer = cast(GroundedAnswer, run.cases[0].answer)
    answer.citations[0].document_id = "foreign.py"
    review.run_sha256 = fingerprint(run)
    review.cases[0].answer_sha256 = fingerprint(answer)
    with pytest.raises(ValueError, match="citations"):
        score(run, review)
