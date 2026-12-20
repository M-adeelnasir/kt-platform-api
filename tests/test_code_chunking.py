"""AST boundaries, complete original spans, parser limits, and semantic parents."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ai.code_chunking import (
    AST_POLICY,
    WORD_POLICY,
    CodeChunkingError,
    chunk_lines,
    chunk_python,
    source_chunks,
)
from ai.context import EvidenceChunk, plan_context


def test_decorators_methods_and_async_keep_original_source_and_parent_boundaries() -> None:
    text = (
        "# café before definitions\r\n"
        '@decorate("é")\r\nasync def task():\r\n    return "😀"\r\n\r\n'
        'class Service:\r\n    """Class context."""\r\n    value = 42\r\n'
        "    @staticmethod\r\n    def run():\r\n        return 42\r\n"
        "    def stop(self):\r\n        pass\r\n"
        "# final comment\r\n"
    )
    pieces = chunk_python(text)
    assert [p.symbol for p in pieces] == [
        None,
        "task",
        "Service",
        "Service.run",
        "Service.stop",
        None,
    ]
    assert pieces[1].text.startswith('@decorate("é")\r\nasync def')
    assert pieces[3].text.startswith("    @staticmethod\r\n")
    assert pieces[2].parent_key == pieces[3].parent_key == pieces[4].parent_key
    assert pieces[1].parent_key != pieces[2].parent_key
    covered: set[int] = set()
    for i, piece in enumerate(pieces):
        assert piece.ordinal == i
        assert piece.text == text[piece.start_char : piece.end_char]
        assert piece.start_line == text.count("\n", 0, piece.start_char) + 1
        assert piece.end_line == text.count("\n", 0, piece.end_char - 1) + 1
        covered.update(range(piece.start_char, piece.end_char))
    assert all(m.start() in covered for m in re.finditer(r"\S", text))
    assert pieces[-1].text == "# final comment\r\n"


def test_large_function_splits_on_lines_without_crossing_into_next_function() -> None:
    first = "def large():\n" + "    value += 1\n" * 400
    second = "def next_task():\n    return 2\n"
    pieces = chunk_python(first + second)
    large = [p for p in pieces if p.symbol == "large"]
    assert len(large) > 1
    assert "".join(p.text for p in large) == first
    assert len({p.parent_key for p in large}) == 1
    assert all(len(p.text.split()) <= 450 for p in pieces)
    assert all("next_task" not in p.text for p in large)
    assert pieces[-1].text == second


@pytest.mark.parametrize("text", ["def broken(:\n", "x = (\n", "\x00", "    unexpected = 1\n"])
def test_invalid_python_is_not_silently_indexed_with_another_policy(text: str) -> None:
    with pytest.raises(CodeChunkingError, match="parseable"):
        chunk_python(text)


@pytest.mark.parametrize(
    "text",
    ["#" + "x" * 200001, "value = '" + "x" * 17000 + "'\n"],
    ids=["source-bytes", "single-line"],
)
def test_source_and_single_line_budgets_are_hard_limits(text: str) -> None:
    with pytest.raises(CodeChunkingError, match="budget"):
        chunk_python(text)


def test_raw_line_control_preserves_layout_and_matches_ast_byte_word_caps() -> None:
    text = "# module\n" + "value = 1\n" * 600
    pieces = chunk_lines(text)
    assert "".join(p.text for p in pieces) == text
    assert all(len(p.text.split()) <= 450 and len(p.text.encode()) <= 16384 for p in pieces)
    assert all(p.parent_key is None for p in pieces)


def test_bom_and_universal_line_boundaries_do_not_use_utf8_columns_as_characters() -> None:
    text = '\ufefflabel = "é😀"\rdef café():\r    return label\r'
    pieces = chunk_python(text)
    assert pieces[0].text.startswith("\ufefflabel")
    assert pieces[-1].symbol == "café"
    assert pieces[-1].text == text[pieces[-1].start_char : pieces[-1].end_char]
    assert chunk_python(" \n\t") == []


def test_ast_strategy_keeps_non_python_word_policy_explicit() -> None:
    text = "# README\nThis is prose."
    assert source_chunks(text, "readme.md", AST_POLICY) == source_chunks(
        text, "readme.md", WORD_POLICY
    )
    with pytest.raises(CodeChunkingError, match="unknown"):
        source_chunks(text, "file.py", "unversioned")


def test_semantic_parent_expansion_respects_class_members_not_ordinal_pairs() -> None:
    pieces = chunk_python(
        "class C:\n    x = 1\n    def first(self):\n        pass\n"
        "    def second(self):\n        pass\n\ndef other():\n    pass\n"
    )
    children = [
        EvidenceChunk(
            str(p.ordinal), "doc", p.ordinal, p.text, parent_key=p.parent_key, symbol=p.symbol
        )
        for p in pieces
    ]
    anchor = next(c for c in children if c.symbol == "C.second")
    selected = plan_context([anchor], children, expand=True)
    assert {c.symbol for c in selected.chunks} == {"C", "C.first", "C.second"}
    assert all(c.symbol != "other" for c in selected.chunks)


def test_ast_node_budget_rejects_dense_syntax_before_chunk_generation() -> None:
    with pytest.raises(CodeChunkingError, match="node budget"):
        chunk_python("x = 1\n" * 3500)


def test_parser_never_executes_source_side_effects(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    text = f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n"
    assert chunk_python(text)
    assert not marker.exists()
