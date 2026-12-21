"""Conservative bounded re-export candidates from module-level from-import syntax."""

from __future__ import annotations

import ast
from collections import Counter

from ai.developer_index import ImportEdge
from ai.python_references import module_name
from ai.source_facts import MAX_NODES, MAX_SOURCE_BYTES, SourceFactsUnavailable


def import_edges(path: str, text: str) -> list[ImportEdge]:
    if len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise SourceFactsUnavailable("import source byte budget exceeded")
    try:
        tree = ast.parse(text.removeprefix("\ufeff"), feature_version=(3, 12))
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise SourceFactsUnavailable("unsupported import syntax") from exc
    bindings: Counter[str] = Counter()
    dynamic = False
    for i, node in enumerate(ast.walk(tree)):
        if i >= MAX_NODES:
            raise SourceFactsUnavailable("import graph AST budget exceeded")
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings[node.id] += 1
        elif isinstance(node, ast.arg):
            bindings[node.arg] += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings[node.name] += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in node.names:
                bindings[name.asname or name.name.split(".")[0]] += 1
                dynamic |= name.name == "*"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            dynamic = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            dynamic |= node.func.id in {"exec", "eval", "globals", "locals"}
    return [
        ImportEdge(
            path=path,
            module=node.module or "",
            level=node.level,
            imported=name.name,
            local=name.asname or name.name,
            shadowed=dynamic or bindings[name.asname or name.name] > 1,
        )
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        for name in node.names
        if name.name != "*"
    ]


def reexport_candidates(
    edges: list[ImportEdge],
    *,
    target_module: str,
    name: str,
    module_root: str,
    max_hops: int,
) -> list[tuple[str, str, list[str]]]:
    if not 1 <= max_hops <= 4:
        raise ValueError("re-export traversal requires 1 to 4 hops")
    result: list[tuple[str, str, list[str]]] = [(target_module, name, [])]
    seen = {(target_module, name)}
    for depth in range(max_hops):
        frontier = [r for r in result if len(r[2]) == depth]
        for module, symbol, chain in frontier:
            first, _, tail = symbol.partition(".")
            for edge in edges:
                destination = module_name(edge.path, module_root)
                if destination is None or edge.shadowed or edge.imported != first:
                    continue
                package = (
                    destination.split(".")
                    if edge.path.endswith("/__init__.py")
                    else destination.split(".")[:-1]
                )
                imported_module = edge.module
                if edge.level:
                    if edge.level > len(package):
                        continue
                    imported_module = ".".join(
                        [*package[: len(package) - edge.level + 1], *filter(None, [edge.module])]
                    )
                if imported_module != module:
                    continue
                alias = edge.local + ("." + tail if tail else "")
                if (destination, alias) in seen:
                    continue
                seen.add((destination, alias))
                result.append((destination, alias, [*chain, module]))
                if len(result) > 128:
                    raise SourceFactsUnavailable("re-export candidate budget exceeded")
    return result
