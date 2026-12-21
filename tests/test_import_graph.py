"""Re-export chains stay bounded, conservative, rooted, and cycle-safe."""

import pytest

from ai.import_graph import import_edges, reexport_candidates


def test_relative_alias_chain_and_cycle_have_explicit_provenance() -> None:
    edges = [
        *import_edges("src/pkg/api.py", "from .impl import work as public\n"),
        *import_edges("src/pkg/__init__.py", "from .api import public as run\n"),
        *import_edges("src/pkg/impl.py", "from . import run as loop\ndef work(): pass\n"),
    ]
    result = reexport_candidates(
        edges, target_module="pkg.impl", name="work", module_root="src", max_hops=3
    )
    assert ("pkg.api", "public", ["pkg.impl"]) in result
    assert ("pkg", "run", ["pkg.impl", "pkg.api"]) in result
    assert len(result) <= 4
    assert (
        len(
            reexport_candidates(
                edges, target_module="pkg.impl", name="work", module_root="src", max_hops=1
            )
        )
        == 2
    )


@pytest.mark.parametrize(
    "body",
    [
        "from pkg.impl import work as public\npublic = other\n",
        "if enabled:\n    from pkg.impl import work as public\n",
        "from pkg.impl import *\n",
        "from pkg.impl import work as public\nexec(payload)\n",
    ],
)
def test_ambiguous_dynamic_or_conditional_exports_are_not_followed(body: str) -> None:
    result = reexport_candidates(
        import_edges("pkg/api.py", body),
        target_module="pkg.impl",
        name="work",
        module_root="",
        max_hops=3,
    )
    assert result == [("pkg.impl", "work", [])]
