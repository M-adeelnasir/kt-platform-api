"""Question transforms and full-answer timing keep failures and fallbacks explicit."""

from __future__ import annotations

import uuid

import httpx
import pytest

from evals.answer_latency import ask, report
from evals.query_handling import identifiers, keywords, parts, query_lines, variants


def test_rule_based_transforms() -> None:
    assert keywords("How does the retry_policy work?") == "retry_policy work?"
    assert keywords("What is it?") == "What is it?"
    assert identifiers("Does ingest_text or loadConfig use JSON?") == "ingest_text loadConfig JSON"
    assert parts("Which model tag and vector dimension are configured?") == [
        "Which model tag",
        "vector dimension are configured",
    ]
    assert parts("How does retry work?") == []
    assert query_lines("1. alpha\n\n- beta\n`gamma`\ndelta") == ["alpha", "beta", "gamma"]


def test_model_variants_exist_only_with_a_model_and_keep_the_original_question() -> None:
    asked: list[str] = []

    def search(query: str) -> list[object]:
        asked.append(query)
        return []

    assert "model_rewrite" not in variants(search, search, None)  # type: ignore[arg-type]
    methods = variants(search, search, lambda system, q: "")  # type: ignore[arg-type]
    methods["model_hypothetical_answer"]("original")
    assert set(asked) == {"original"}


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (200, {"abstained": False}, "answered"),
        (200, {"abstained": True}, "abstained"),
        (503, {"detail": "unavailable"}, "http_503"),
    ],
)
def test_ask_classifies_outcomes(status: int, body: dict[str, object], expected: str) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    with httpx.Client(transport=transport, base_url="http://test") as client:
        assert ask(client, uuid.uuid4(), "q")[0] == expected


def test_report_separates_first_request_and_excludes_failures_from_timing() -> None:
    result = report(
        [
            ("answered", 9000),
            ("answered", 100),
            ("http_503", 1),
            ("abstained", 50),
            ("answered", 300),
        ]
    )
    assert result["first_request"] == {"outcome": "answered", "ms": 9000}
    assert result["answered"] == {"requests": 2, "p50_ms": 100, "p95_ms": 300, "max_ms": 300}
    assert result["outcomes"] == {"answered": 3, "http_503": 1, "abstained": 1}
    assert report([("timeout", 5), ("timeout", 5)])["answered"] is None
