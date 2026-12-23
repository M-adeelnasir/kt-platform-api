"""Import associations, incomplete syntax coverage, and original Unicode coordinates."""

from __future__ import annotations

import pytest

from ai.python_references import (
    ReferencesCapacityError,
    mention_pattern,
    mentions,
    module_name,
    syntax_references,
)
from ai.source_facts import SourceFactsUnavailable


@pytest.mark.parametrize(
    "statement,expression",
    [
        ("from pkg.target import work as run", "run"),
        ("import pkg.target as t", "t.work"),
        ("import pkg.target", "pkg.target.work"),
        ("from pkg import target as t", "t.work"),
        ("from .target import work", "work"),
        ("from . import target", "target.work"),
    ],
)
def test_direct_import_aliases_and_relative_modules(statement: str, expression: str) -> None:
    text = f'{statement}\n{expression}()\n# {expression}()\n"{expression}"\n'
    refs = syntax_references(
        text, path="pkg/use.py", module="pkg.use", target_module="pkg.target", name="work"
    )
    assert [r.kind for r in refs] == ["import", "load"]
    assert refs[1].reason == "import_associated_load"
    assert refs[1].spelling == expression
    assert all(text[r.start : r.end] == r.spelling for r in refs)


@pytest.mark.parametrize(
    "extra",
    [
        "work = other\n",
        "def f(work): return work\n",
        "from other import work\n",
        "from other import *\n",
        "exec(payload)\n",
    ],
)
def test_shadowing_and_dynamic_constructs_are_explicit(extra: str) -> None:
    text = "from pkg.target import work\n" + extra + "work()\n"
    refs = syntax_references(
        text, path="use.py", module="use", target_module="pkg.target", name="work"
    )
    loads = [r for r in refs if r.kind == "load"]
    assert loads and all(r.reason == "possible_shadowing_or_dynamic_scope" for r in loads)


def test_conditional_reexport_dynamic_and_instance_resolution_are_not_invented() -> None:
    text = (
        "if flag:\n    from pkg.target import work\n"
        "def f():\n    from pkg.target import work\n"
        "from facade import work\nwork()\n"
        "instance.work()\nimportlib.import_module('pkg.target').work()\n"
    )
    assert (
        syntax_references(
            text, path="use.py", module="use", target_module="pkg.target", name="work"
        )
        == []
    )


def test_package_relative_import_qualified_definition_and_unicode_spans() -> None:
    text = '\ufefffrom ..target import Client as C\r\nlabel = "café\u2028"; C.fetch()\r\n'
    refs = syntax_references(
        text,
        path="pkg/sub/__init__.py",
        module="pkg.sub",
        target_module="pkg.target",
        name="Client.fetch",
    )
    assert [r.spelling for r in refs] == ["from ..target import Client as C", "C.fetch"]
    assert all(text[r.start : r.end] == r.spelling for r in refs)


def test_local_definition_and_recursive_name_are_syntax_candidates() -> None:
    text = "def work():\n    return work()\n"
    refs = syntax_references(
        text, path="pkg/target.py", module="pkg.target", target_module="pkg.target", name="work"
    )
    assert len(refs) == 1 and refs[0].reason == "local_name_load"


@pytest.mark.parametrize(
    "text,error",
    [
        ("def broken(:", SourceFactsUnavailable),
        ("x=1\ry=2", SourceFactsUnavailable),
        ("#" + "x" * 200001, ReferencesCapacityError),
        ("from pkg.target import work\n" + "work()\n" * 65, ReferencesCapacityError),
        ("x=1\n" * 3000, ReferencesCapacityError),
    ],
    ids=["syntax", "bare-cr", "bytes", "matches", "nodes"],
)
def test_parser_and_result_budgets(text: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        syntax_references(
            text, path="use.py", module="use", target_module="pkg.target", name="work"
        )


def test_module_root_is_explicit_and_never_uses_host_import_path() -> None:
    assert module_name("src/pkg/target.py", "src") == "pkg.target"
    assert module_name("src/pkg/__init__.py", "src") == "pkg"
    assert module_name("elsewhere/target.py", "src") is None
    assert module_name("pkg/bad-name.py") is None
    assert module_name("__init__.py") is None


@pytest.mark.parametrize(
    "path,module,text",
    [
        ("use.py", "use", "import pkg.target\n"),
        ("use.py", "use", "import pkg.target as t\nt.work()\n"),
        ("use.py", "use", "from pkg import target\ntarget.work()\n"),
        ("use.py", "use", "from pkg.target import work as run\nrun()\n"),
        ("pkg/use.py", "pkg.use", "from . import target\n"),
        ("pkg/use.py", "pkg.use", "from .target import (\n    work,\n)\n"),
        ("pkg/target.py", "pkg.target", "def work(): work()\n"),
        ("use.py", "use", "from pkg.target import \uff57ork\n\uff57ork()\n"),
    ],
)
def test_screening_keeps_every_file_the_parser_would_match(
    path: str, module: str, text: str
) -> None:
    assert syntax_references(
        text, path=path, module=module, target_module="pkg.target", name="work"
    )
    assert mentions(text, mention_pattern("pkg.target", "work"))


def test_screening_rules_out_only_whole_identifier_misses() -> None:
    pattern = mention_pattern("pkg.target", "Worker.run")
    assert mentions("Worker()", pattern) and mentions("import target", pattern)
    assert not mentions("workers = targets.Workers()", pattern)
    reexport = mention_pattern("pkg.api", "Worker", reexport=True)
    assert mentions("from pkg.api import Worker", reexport)
    assert not mentions("import pkg.api", reexport)
