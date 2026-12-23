"""Hand-calculated schema comparison and fixed-control/development-split guards."""

import copy
import json

import pytest

from ai.rag import ContextChunk
from ai.types import GroundedAnswer, LLMResult
from evals.answer_quality import AnswerRun, capture
from evals.answer_quality_compare import compare
from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import load_dataset
from tests.test_answer_quality import sample


def runs() -> tuple[AnswerRun, AnswerRun]:
    baseline, _ = sample()
    baseline.generation = {
        "model": "model",
        "digest": "digest",
        "temperature": 0.0,
        "num_ctx": 8192,
        "top_k": 5,
        "max_output_tokens": 256,
        "timeout_seconds": 120,
        "structured_output_requested": False,
    }
    candidate = copy.deepcopy(baseline)
    candidate.generation["structured_output_requested"] = True
    baseline.cases[0].raw_generation = LLMResult(model="model", text="{}")
    baseline.cases[0].answer = GroundedAnswer(answer="Unknown", abstained=True)
    candidate.cases[0].raw_generation = LLMResult(
        model="model",
        text=json.dumps(
            {
                "answer": "Retries are five. Backups are daily.",
                "citations": [1, 2],
                "abstained": False,
            }
        ),
    )
    return baseline, candidate


def test_schema_comparison_counts_validity_without_calling_it_semantic_support() -> None:
    baseline, candidate = runs()
    result = compare(baseline, candidate)
    assert result["summaries"]["baseline"]["schema_valid_rate"] == 0
    assert result["summaries"]["candidate"]["schema_valid_rate"] == 1
    assert "support_precision" not in result["summaries"]["candidate"]


@pytest.mark.parametrize(
    "field", ["model", "digest", "num_ctx", "top_k", "max_output_tokens", "timeout_seconds"]
)
def test_comparison_rejects_changed_inference_controls(field: str) -> None:
    baseline, candidate = runs()
    candidate.generation[field] = "changed"
    with pytest.raises(ValueError, match="inference control"):
        compare(baseline, candidate)


def test_comparison_rejects_changed_evidence_and_allows_only_matched_questions() -> None:
    baseline, candidate = runs()
    candidate.cases[0].evidence[0].text = "changed source"
    with pytest.raises(ValueError, match="evidence"):
        compare(baseline, candidate)


def test_capture_subset_refuses_reserved_questions() -> None:
    dataset = load_dataset(DEFAULT_DATASET)
    first = next(q.question_id for q in dataset.questions if q.split == "dev")
    reserved = next(q.question_id for q in dataset.questions if q.split == "test")

    def provider(question: str, context: list[ContextChunk]) -> GroundedAnswer:
        return GroundedAnswer(answer="Unknown", abstained=True)

    result = capture(dataset, generator=provider, question_ids={first})
    assert len(result.cases) == 1 and result.cases[0].question_id == first
    with pytest.raises(ValueError, match="development-only"):
        capture(dataset, generator=provider, question_ids={reserved})
