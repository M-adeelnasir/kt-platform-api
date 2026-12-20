"""Python 3.12 AST boundaries with original layout and exact source spans.

No source execution, name resolution, or claims about runtime behavior. Parser
coordinates select whole physical lines, avoiding byte-column/code-point confusion.
"""

from __future__ import annotations

import ast
import re
from typing import Literal

from ai.chunking import SourceChunk, chunk_source, estimate_tokens

WORD_POLICY: Literal["git-utf8-words450-overlap68-v1"] = "git-utf8-words450-overlap68-v1"
AST_POLICY: Literal["git-python-ast450-v1"] = "git-python-ast450-v1"
ChunkPolicy = Literal["git-utf8-words450-overlap68-v1", "git-python-ast450-v1"]
MAX_SOURCE_BYTES = 200000
MAX_AST_NODES = 10000
MAX_CHILD_WORDS = 450
MAX_CHILD_BYTES = 16384
Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


class CodeChunkingError(ValueError):
    """The selected source cannot be represented within this versioned policy."""


def _lines(text: str) -> list[tuple[int, int]]:
    return [
        (m.start(), m.end())
        for m in re.finditer(r"[^\r\n]*(?:\r\n|\r|\n|$)", text)
        if m.end() > m.start()
    ]


def _check_size(text: str) -> None:
    if len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise CodeChunkingError("source exceeds AST policy byte budget")


def _pack(
    text: str,
    lo: int,
    hi: int,
    lines: list[tuple[int, int]],
    *,
    parent_key: str | None,
    symbol: str | None,
) -> list[SourceChunk]:
    result: list[SourceChunk] = []
    start, words, size = lo, 0, 0

    def emit(end: int) -> None:
        body = text[start:end]
        if body.strip():
            result.append(
                SourceChunk(
                    0,
                    body,
                    estimate_tokens(body),
                    start,
                    end,
                    text.count("\n", 0, start) + 1,
                    text.count("\n", 0, end - 1) + 1,
                    parent_key,
                    symbol,
                )
            )

    for line_lo, line_hi in lines:
        if line_lo < lo or line_hi > hi:
            continue
        line = text[line_lo:line_hi]
        count, length = len(line.split()), len(line.encode("utf-8"))
        if count > MAX_CHILD_WORDS or length > MAX_CHILD_BYTES:
            raise CodeChunkingError("individual source line exceeds AST child budget")
        if words + count > MAX_CHILD_WORDS or size + length > MAX_CHILD_BYTES:
            emit(line_lo)
            start, words, size = line_lo, 0, 0
        words += count
        size += length
    emit(hi)
    return result


def _number(chunks: list[SourceChunk]) -> list[SourceChunk]:
    from dataclasses import replace

    return [replace(chunk, ordinal=i) for i, chunk in enumerate(chunks)]


def chunk_lines(text: str) -> list[SourceChunk]:
    """Raw line-packing control with the same child size caps as AST, no overlap."""
    _check_size(text)
    return _number(_pack(text, 0, len(text), _lines(text), parent_key=None, symbol=None))


def chunk_python(text: str) -> list[SourceChunk]:
    _check_size(text)
    try:
        tree = ast.parse(text.removeprefix("\ufeff"), feature_version=(3, 12))
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise CodeChunkingError("source is not parseable under the Python 3.12 AST policy") from exc
    for count, _ in enumerate(ast.walk(tree), 1):
        if count > MAX_AST_NODES:
            raise CodeChunkingError("source exceeds AST node budget")
    lines = _lines(text)
    result: list[SourceChunk] = []

    def start_of(node: Definition) -> int:
        first_line = min([node.lineno, *[d.lineno for d in node.decorator_list]])
        return lines[first_line - 1][0]

    def emit(lo: int, hi: int, symbol: str | None, cuts: list[tuple[int, str | None]]) -> None:
        parent_key = f"ast-v1:{lo}:{hi}"
        boundaries = [(lo, symbol), *[(cut, name) for cut, name in cuts if lo < cut < hi]]
        for i, (start, name) in enumerate(boundaries):
            end = boundaries[i + 1][0] if i + 1 < len(boundaries) else hi
            result.extend(_pack(text, start, end, lines, parent_key=parent_key, symbol=name))

    cursor = 0
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        lo = start_of(node)
        hi = lines[(node.end_lineno or node.lineno) - 1][1]
        if lo > cursor:
            emit(cursor, lo, None, [])
        cuts: list[tuple[int, str | None]] = []
        if isinstance(node, ast.ClassDef):
            cuts = [
                (start_of(member), f"{node.name}.{member.name}")
                for member in node.body
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
        emit(lo, hi, node.name, cuts)
        cursor = hi
    if cursor < len(text):
        emit(cursor, len(text), None, [])
    return _number(result)


def source_chunks(text: str, path: str, policy: str) -> list[SourceChunk]:
    if policy == WORD_POLICY:
        return chunk_source(text)
    if policy == AST_POLICY:
        return chunk_python(text) if path.casefold().endswith(".py") else chunk_source(text)
    raise CodeChunkingError("unknown repository chunking policy")
