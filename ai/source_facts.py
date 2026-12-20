"""Bounded Python syntax facts. Never import, evaluate, or execute indexed source.

Only direct module/class definitions are admitted, with duplicate qualified names
excluded. Every fact's whole definition must fit inside the cited original span.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from ai.types import SourceFact, SourceReference

MAX_SOURCE_BYTES = 200000
MAX_NODES = 10000
MAX_DEFINITIONS = 256
MAX_FACTS = 32
MAX_CATALOGUE_BYTES = 12288
Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


class SourceFactsUnavailable(ValueError):
    """Syntax or source resource limits prevent a catalogue; no absence inference."""


class SourceFactIntegrityError(ValueError):
    """A catalogue reference differs from the original source."""


@dataclass(frozen=True)
class _Definition:
    name: str
    node: Definition
    start: int
    end: int
    first_line: int


def _inline(value: str) -> str:
    # A variable Markdown code fence prevents source strings becoming formatting/HTML.
    fence = "`" * (1 + max((len(m.group()) for m in re.finditer(r"`+", value)), default=0))
    return f"{fence} {value} {fence}"


def _literal(node: ast.expr) -> str | None:
    value: object
    if isinstance(node, ast.Constant):
        value = node.value
    elif (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        number = node.operand.value
        assert isinstance(number, (int, float)) and not isinstance(number, bool)
        value = -number if isinstance(node.op, ast.USub) else +number
    else:
        return None
    if value is not None and type(value) not in (str, bool, int, float):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, int) and value.bit_length() > 128:
        return None
    if isinstance(value, str) and len(value) > 160:
        return None
    return repr(value)


class PythonSourceIndex:
    def __init__(self, text: str) -> None:
        if len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise SourceFactsUnavailable("Python source byte budget exceeded")
        if re.search(r"\r(?!\n)", text):
            raise SourceFactsUnavailable("bare-CR source coordinates are not supported")
        parsed = text.removeprefix("\ufeff")
        try:
            tree = ast.parse(parsed, feature_version=(3, 12))
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            raise SourceFactsUnavailable("source is not parseable as Python 3.12") from exc
        for count, _ in enumerate(ast.walk(tree), 1):
            if count > MAX_NODES:
                raise SourceFactsUnavailable("Python AST node budget exceeded")
        self.text = text
        self.sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        base = len(text) - len(parsed)
        lines = [m for m in re.finditer(r"[^\r\n]*(?:\r\n|\r|\n|$)", parsed) if m.end() > m.start()]
        definitions: list[_Definition] = []

        def visit(body: list[ast.stmt], prefix: str = "", depth: int = 0) -> None:
            if depth > 8:
                raise SourceFactsUnavailable("Python class nesting budget exceeded")
            for node in body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if len(definitions) >= MAX_DEFINITIONS:
                    raise SourceFactsUnavailable("Python definition budget exceeded")
                first = min([node.lineno, *[d.lineno for d in node.decorator_list]])
                end_line = lines[(node.end_lineno or node.lineno) - 1]
                # AST columns count UTF-8 bytes, while stored coordinates count characters.
                end_column = len(
                    end_line.group().encode("utf-8")[: node.end_col_offset].decode("utf-8")
                )
                name = f"{prefix}.{node.name}" if prefix else node.name
                definitions.append(
                    _Definition(
                        name,
                        node,
                        base + lines[first - 1].start(),
                        base + end_line.start() + end_column,
                        first,
                    )
                )
                if isinstance(node, ast.ClassDef):
                    visit(node.body, name, depth + 1)

        visit(tree.body)
        counts = Counter(d.name for d in definitions)
        self.definitions = [
            d
            for d in definitions
            if all(
                counts[".".join(d.name.split(".")[:i])] <= 1
                for i in range(1, len(d.name.split(".")) + 1)
            )
        ]

    def facts_for(
        self,
        chunk_id: str,
        reference: SourceReference,
        *,
        symbol: str | None = None,
        definitions_only: bool = False,
    ) -> tuple[SourceFact, ...]:
        if (
            reference.content_sha256 != self.sha256
            or not reference.path.lower().endswith(".py")
            or not 0 <= reference.start_char < reference.end_char <= len(self.text)
            or self.text.count("\n", 0, reference.start_char) + 1 != reference.start_line
            or self.text.count("\n", 0, reference.end_char - 1) + 1 != reference.end_line
        ):
            raise SourceFactIntegrityError("source fact reference differs from original text")
        facts = []
        for definition in self.definitions:
            if (
                (symbol is not None and definition.name != symbol)
                or len(definition.name) > 128
                or not reference.start_char
                <= definition.start
                < definition.end
                <= reference.end_char
            ):
                continue
            node = definition.node
            source = reference.model_copy(
                update={
                    "start_char": definition.start,
                    "end_char": definition.end,
                    "start_line": self.text.count("\n", 0, definition.start) + 1,
                    "end_line": self.text.count("\n", 0, definition.end - 1) + 1,
                    "symbol": definition.name,
                }
            )
            location = (
                f"Source {_inline(reference.path)} at commit {_inline(reference.commit)} "
                f"(lines {source.start_line}-{source.end_line})"
            )
            kind = (
                "class"
                if isinstance(node, ast.ClassDef)
                else ("async function" if isinstance(node, ast.AsyncFunctionDef) else "function")
            )
            records: list[tuple[str | None, str]] = [
                (
                    None,
                    f"{location} contains the Python {kind} definition {_inline(definition.name)}.",
                )
            ]
            if not definitions_only and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                positional = [*node.args.posonlyargs, *node.args.args]
                defaults = [
                    *zip(
                        positional[len(positional) - len(node.args.defaults) :],
                        node.args.defaults,
                        strict=True,
                    ),
                    *[
                        (arg, value)
                        for arg, value in zip(
                            node.args.kwonlyargs, node.args.kw_defaults, strict=True
                        )
                        if value is not None
                    ],
                ]
                for arg, value in defaults:
                    literal = _literal(value)
                    if literal is not None and len(arg.arg) <= 128:
                        records.append(
                            (
                                arg.arg,
                                f"{location} declares parameter {_inline(arg.arg)} of "
                                f"{_inline(definition.name)} with the literal default "
                                f"{_inline(literal)}.",
                            )
                        )
            for parameter, text in records:
                if len(text) > 1200:
                    continue
                operation = "python_definition" if parameter is None else "python_literal_default"
                identity = json.dumps(
                    {
                        "chunk_id": chunk_id,
                        "source": source.model_dump(),
                        "operation": operation,
                        "parameter": parameter,
                        "text": text,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                facts.append(
                    SourceFact(
                        id="sf_" + hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                        chunk_id=chunk_id,
                        operation=operation,
                        symbol=definition.name,
                        parameter=parameter,
                        text=text,
                        source=source,
                    )
                )
                if len(facts) > MAX_FACTS:
                    raise SourceFactsUnavailable("source fact count budget exceeded")
        return tuple(facts)
