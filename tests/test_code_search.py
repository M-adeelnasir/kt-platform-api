"""Query/result contracts and original UTF-8 excerpt coordinates."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError

from ai.code_search_types import CodeSearchRequest, CodeSearchResult
from core.code_search import bounded_excerpt


@pytest.mark.parametrize(
    "query",
    ["", "   ", "!!!", "x" * 257, "x\ny", "x " * 65],
    ids=["empty", "spaces", "punctuation", "bytes", "control", "tokens"],
)
def test_query_validation_rejects_empty_oversized_and_control_input(query: str) -> None:
    with pytest.raises(ValidationError):
        CodeSearchRequest(query=query)


@pytest.mark.parametrize("top_k", [0, 11, True, 1.0, "5"])
def test_top_k_is_a_strict_bounded_integer(top_k: object) -> None:
    with pytest.raises(ValidationError):
        CodeSearchRequest.model_validate({"query": "needle", "top_k": top_k})


def test_mutually_exclusive_paths_and_query_normalization() -> None:
    with pytest.raises(ValidationError):
        CodeSearchRequest(query="x", path="src/a.py", path_prefix="src")
    assert CodeSearchRequest(query="  HTTPClient ").query == "HTTPClient"


@pytest.mark.parametrize(
    "text",
    [
        "é" * 5000 + "\nneedle_target()\r\n",
        "needle_target()\n" + "😀" * 5000,
        "\ufeffneedle_target()\r\n\r\n",
    ],
    ids=["unicode-prefix", "unicode-suffix", "bom-crlf"],
)
def test_excerpt_limits_preserve_original_unicode_text(text: str) -> None:
    start, excerpt = bounded_excerpt(text, "needle_target")
    assert text[start : start + len(excerpt)] == excerpt
    assert 0 < len(excerpt.encode("utf-8")) <= 4096
    assert "needle_target" in excerpt


def test_result_rejects_missing_hits_wrong_counts_and_foreign_heads() -> None:
    request = CodeSearchRequest(query="needle", source_id=uuid.UUID(int=1))
    base: dict[str, object] = {
        "request": request,
        "candidate_chunks_checked": 1,
        "ranked_matches": 0,
        "has_more": False,
    }
    updates: list[dict[str, object]] = [
        {"has_more": True},
        {"ranked_matches": 1},
        {
            "heads": [
                {
                    "source_id": str(uuid.UUID(int=2)),
                    "repository_key": "foreign",
                    "commit": "a" * 40,
                }
            ]
        },
    ]
    for update in updates:
        with pytest.raises(ValidationError):
            CodeSearchResult.model_validate({**base, **update})
