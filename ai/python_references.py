"""Bounded one-hop Python import/name syntax associations; never load source modules."""

from __future__ import annotations

import ast
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from ai.reference_types import ReferenceKind, ReferenceReason
from ai.source_facts import MAX_NODES, MAX_SOURCE_BYTES, SourceFactsUnavailable


class ReferencesCapacityError(SourceFactsUnavailable):
    pass


def module_name(path: str, root: str = "") -> str | None:
    if root:
        if not path.startswith(root + "/"):
            return None
        path = path[len(root) + 1 :]
    if not path.endswith(".py"):
        return None
    parts = path[:-3].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    if not parts or any(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", p) is None for p in parts):
        return None
    return ".".join(parts)


def importing_roots(path: str, texts: Iterable[str], *, current: str = "") -> list[str]:
    """Other folders under which `path` has a module name that some text imports absolutely."""
    folders = path.split("/")[:-1]
    names = {
        root: name
        for root in ("/".join(folders[:depth]) for depth in range(len(folders) + 1))
        if root != current and (name := module_name(path, root)) is not None
    }
    if not names:
        return []
    imported = re.compile(
        r"^[ \t]*(?:from|import)[ \t]+("
        + "|".join(sorted(map(re.escape, names.values()), key=len, reverse=True))
        + r")(?![\w.])",
        re.MULTILINE,
    )
    found = {match.group(1) for text in texts for match in imported.finditer(text)}
    return [root for root, name in names.items() if name in found]


@dataclass(frozen=True)
class SyntaxReference:
    kind: ReferenceKind
    reason: ReferenceReason
    spelling: str
    start: int
    end: int


def mention_pattern(module: str, symbol: str, *, reexport: bool = False) -> re.Pattern[str]:
    """Match text that could refer to a target; a file without a match cannot.

    Every association `syntax_references` reports needs the symbol's first name or the module's
    last segment as an identifier: absolute, relative, aliased, and package imports, and uses in
    the defining module. Re-exports need the symbol itself, because importing a module that merely
    also imports the target says nothing about the target.
    """
    names = {symbol.split(".")[0]} | (set() if reexport else {module.split(".")[-1]})
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(names))) + r")(?!\w)")


def mentions(text: str, pattern: re.Pattern[str]) -> bool:
    # Python compares identifiers after NFKC normalization, so the text must be compared that way.
    return (
        pattern.search(text if text.isascii() else unicodedata.normalize("NFKC", text)) is not None
    )


def _chain(node: ast.AST) -> tuple[str, ...]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
        if len(parts) > 32:
            return ()
    return (node.id, *reversed(parts)) if isinstance(node, ast.Name) else ()


@dataclass(frozen=True)
class ParsedPython:
    """One bounded parse, reusable for every target checked against the same file."""

    text: str
    tree: ast.Module
    nodes: list[ast.AST]
    parents: dict[ast.AST, ast.AST]
    lines: list[str]
    offsets: list[int]

    def span(self, node: ast.expr | ast.stmt) -> tuple[int, int]:
        assert node.end_lineno is not None and node.end_col_offset is not None
        return (
            self._offset(node.lineno, node.col_offset),
            self._offset(node.end_lineno, node.end_col_offset),
        )

    def _offset(self, line: int, column: int) -> int:
        prefix = self.lines[line - 1].encode("utf-8")[:column]
        return self.offsets[line - 1] + len(prefix.decode("utf-8"))


def parse_python(text: str) -> ParsedPython:
    if len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ReferencesCapacityError("Python source byte budget exceeded")
    if re.search(r"\r(?!\n)", text):
        raise SourceFactsUnavailable("unsupported bare-CR source coordinates")
    parsed = text.removeprefix("\ufeff")
    try:
        tree = ast.parse(parsed, feature_version=(3, 12))
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise SourceFactsUnavailable("unsupported Python syntax") from exc
    nodes = []
    for node in ast.walk(tree):
        nodes.append(node)
        if len(nodes) > MAX_NODES:
            raise ReferencesCapacityError("Python AST node budget exceeded")
    parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
    lines = parsed.split("\n")
    offsets = [len(text) - len(parsed)]
    for line in lines:
        offsets.append(offsets[-1] + len(line) + 1)
    return ParsedPython(text, tree, nodes, parents, lines, offsets)


def syntax_references(
    source: str | ParsedPython,
    *,
    path: str,
    module: str,
    target_module: str,
    name: str,
    limit: int = 64,
) -> list[SyntaxReference]:
    parsed = parse_python(source) if isinstance(source, str) else source
    text, tree, nodes, parents, span = (
        parsed.text,
        parsed.tree,
        parsed.nodes,
        parsed.parents,
        parsed.span,
    )

    # Each expression maps to a textual import association, not a binding proof.
    expressions: dict[tuple[str, ...], ReferenceReason] = {}
    bindings: Counter[str] = Counter()
    dynamic = False
    result = []
    wanted = tuple(name.split("."))
    if module == target_module:
        expressions[wanted] = "local_name_load"
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings[node.id] += 1
        elif isinstance(node, ast.arg):
            bindings[node.arg] += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings[node.name] += 1
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            dynamic = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            dynamic |= node.func.id in {"exec", "eval", "globals", "locals"}
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        # Conditional/function-local imports are intentionally not followed.
        direct = parents.get(node) is tree
        associated = False
        if isinstance(node, ast.Import):
            for alias in node.names:
                bindings[alias.asname or alias.name.split(".")[0]] += 1
                if direct and alias.name == target_module:
                    prefix = tuple((alias.asname or alias.name).split("."))
                    expressions[(*prefix, *wanted)] = "import_associated_load"
                    associated = True
        else:
            package = module.split(".") if path.endswith("/__init__.py") else module.split(".")[:-1]
            imported = node.module or ""
            if node.level:
                if node.level > len(package):
                    continue
                imported = ".".join(
                    [*package[: len(package) - node.level + 1], *filter(None, [imported])]
                )
            for alias in node.names:
                if alias.name == "*":
                    dynamic = True
                    continue
                bindings[alias.asname or alias.name] += 1
                if direct and imported == target_module and alias.name == wanted[0]:
                    expressions[(alias.asname or alias.name, *wanted[1:])] = (
                        "import_associated_load"
                    )
                    associated = True
                elif direct and ".".join(filter(None, [imported, alias.name])) == target_module:
                    expressions[(alias.asname or alias.name, *wanted)] = "import_associated_load"
                    associated = True
        if associated:
            lo, hi = span(node)
            if hi - lo <= 1024:
                result.append(SyntaxReference("import", "direct_import", text[lo:hi], lo, hi))
            else:
                raise ReferencesCapacityError("import statement span budget exceeded")
            if len(result) > limit:
                raise ReferencesCapacityError("reference result budget exceeded")
    for node in nodes:
        if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.Attribute) and parent.value is node:
            continue
        chain = _chain(node)
        reason = expressions.get(chain)
        if reason is None:
            continue
        if dynamic or bindings[chain[0]] > 1:
            reason = "possible_shadowing_or_dynamic_scope"
        lo, hi = span(node)
        if hi - lo > 1024:
            raise ReferencesCapacityError("reference expression span budget exceeded")
        result.append(SyntaxReference("load", reason, text[lo:hi], lo, hi))
        if len(result) > limit:
            raise ReferencesCapacityError("reference result budget exceeded")
    return sorted(result, key=lambda r: (r.start, r.end, r.kind))
