"""Evaluation generation is finite, model-isolated, and preserves failures and held-out data."""

from unittest.mock import Mock

import pytest

from ai.llm import OllamaLLMProvider
from ai.rag import ContextChunk
from ai.types import GroundedAnswer
from evals.answer_quality import capture
from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import load_dataset


def test_evaluation_provider_passes_explicit_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Mock()
    client.chat.return_value = {"message": {"content": "{}"}}
    factory = Mock(return_value=client)
    monkeypatch.setattr("ai.llm.Client", factory)
    provider = OllamaLLMProvider(
        "http://test", "evaluation-only", 8192, max_output_tokens=128, timeout_seconds=15
    )
    provider.generate([], json_mode=True, temperature=0)
    factory.assert_called_once_with(host="http://test", timeout=15)
    options = client.chat.call_args.kwargs["options"]
    assert options == {"num_ctx": 8192, "num_predict": 128, "temperature": 0}


@pytest.mark.parametrize("tokens,timeout", [(0, 1), (8193, 1), (32, 0), (32, 601)])
def test_generation_budget_validation(tokens: int, timeout: float) -> None:
    with pytest.raises(ValueError):
        OllamaLLMProvider(
            "http://test", "test", 8192, max_output_tokens=tokens, timeout_seconds=timeout
        )


def test_capture_uses_every_development_question_and_never_held_out_questions() -> None:
    dataset = load_dataset(DEFAULT_DATASET)
    calls = []

    def generate(question: str, context: list[ContextChunk]) -> GroundedAnswer:
        calls.append(question)
        raise TimeoutError("private provider details")

    result = capture(dataset, generator=generate, max_consecutive_failures=0)
    assert len(result.cases) == 24
    assert set(calls) == {q.question for q in dataset.questions if q.split == "dev"}
    assert not set(calls).intersection(q.question for q in dataset.questions if q.split == "test")
    assert all(c.answer is None and c.error == "TimeoutError" for c in result.cases)
    assert "private provider details" not in result.model_dump_json()


def test_capture_stops_repeated_dependency_failures_without_fake_abstentions() -> None:
    calls = []

    def generate(question: str, context: list[ContextChunk]) -> GroundedAnswer:
        calls.append(question)
        raise TimeoutError()

    result = capture(load_dataset(DEFAULT_DATASET), generator=generate, max_consecutive_failures=2)
    assert len(calls) == 2 and len(result.cases) == 24
    assert sum(c.attempted for c in result.cases) == 2
    assert sum(c.error == "NotAttemptedAfterFailureBudget" for c in result.cases) == 22
    assert all(c.answer is None for c in result.cases)
