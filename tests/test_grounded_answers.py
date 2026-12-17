"""Grounding contract regressions: no model server, database, or cloud dependency."""

from __future__ import annotations

import json

import pytest

from ai.rag import ContextChunk, _parse_answer, generate_grounded_answer

CONTEXT = [
    ContextChunk(
        chunk_id="retry-chunk",
        document_id="runbook",
        text="The billing worker retries failed charges five times.",
        title="Billing runbook",
        url="https://example.test/runbook",
    ),
    ContextChunk(
        chunk_id="schedule-chunk",
        document_id="schedule",
        text="Reconciliation runs at 02:30 UTC.",
    ),
]


@pytest.mark.parametrize(
    "raw",
    [
        "The worker retries forever.",
        "{broken JSON",
        "[]",
        "null",
        '"an answer"',
        "42",
        '{}',
        '{"answer": "Retries forever", "citations": [1]}',
        '{"answer": "Retries forever", "citations": [1], "abstained": "false"}',
        '{"answer": "Retries forever", "citations": "1", "abstained": false}',
        '{"answer": 5, "citations": [1], "abstained": false}',
        '{"answer": "Five", "citations": [1], "abstained": false, "extra": true}',
    ],
)
def test_invalid_model_output_abstains_without_echoing_claims(raw: str) -> None:
    result = _parse_answer(raw, CONTEXT)
    assert result.abstained
    assert result.citations == []
    assert "forever" not in result.answer


@pytest.mark.parametrize("references", [[], [0], [-1], [3], [1, 3], [True], [1.5], ["1"], [None]])
def test_missing_or_invalid_citation_rejects_entire_answer(references: list[object]) -> None:
    raw = json.dumps({"answer": "Unverified claim", "citations": references, "abstained": False})
    result = _parse_answer(raw, CONTEXT)
    assert result.abstained
    assert result.citations == []
    assert "Unverified claim" not in result.answer


def test_valid_answer_resolves_citations_in_order_and_removes_duplicates() -> None:
    raw = json.dumps({"answer": "  Five retries.  ", "citations": [2, 1, 2], "abstained": False})
    result = _parse_answer(raw, CONTEXT)
    assert not result.abstained
    assert result.answer == "Five retries."
    assert [citation.chunk_id for citation in result.citations] == ["schedule-chunk", "retry-chunk"]
    assert result.citations[1].document_id == "runbook"
    assert result.citations[1].url == "https://example.test/runbook"
    assert result.citations[1].snippet == CONTEXT[0].text


@pytest.mark.parametrize("text", ["", "  \n "])
def test_blank_answer_abstains(text: str) -> None:
    result = _parse_answer(
        json.dumps({"answer": text, "citations": [1], "abstained": False}), CONTEXT
    )
    assert result.abstained
    assert result.citations == []


def test_explicit_abstention_discards_model_claims_and_citations() -> None:
    raw = json.dumps({"answer": "Unverified claim", "citations": [1], "abstained": True})
    result = _parse_answer(raw, CONTEXT)
    assert result.abstained
    assert result.citations == []
    assert "Unverified claim" not in result.answer


def test_no_context_abstains_without_calling_model() -> None:
    result = generate_grounded_answer("How many retries?", [])
    assert result.abstained
    assert result.citations == []


def test_citation_cannot_resolve_when_context_is_empty() -> None:
    raw = json.dumps({"answer": "Five retries", "citations": [1], "abstained": False})
    assert _parse_answer(raw, []).abstained
