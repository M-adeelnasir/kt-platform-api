"""Search representation vs evidence, parent boundaries, and exact UTF-8 limits."""

from __future__ import annotations

from dataclasses import replace

import pytest
from pydantic import ValidationError

from ai.chunking import chunk_text
from ai.context import (
    EvidenceChunk,
    SearchDocument,
    markdown_sections,
    plan_context,
    render_context,
    search_texts,
)
from config.settings import Settings


def child(
    identifier: str, ordinal: int, *, doc: str = "doc", text: str = "original"
) -> EvidenceChunk:
    return EvidenceChunk(identifier, doc, ordinal, text, "Source")


def test_parent_groups_do_not_cross_documents_or_expand_recursively() -> None:
    children = [child(str(i), i) for i in range(4)]
    foreign = child("private", 0, doc="other")
    plan = plan_context([children[1]], [*children, foreign], expand=True)
    assert [c.id for c in plan.chunks] == ["1", "0"]
    assert plan.roles == {"1": "matched", "0": "parent_context"}
    assert set(plan.parent_ids.values()) == {"doc:pair-v1:0"}
    assert plan_context([children[2]], children, expand=True).chunks == children[2:4]


def test_ranked_children_have_budget_priority_over_siblings() -> None:
    a, b = child("a", 0, text="é" * 20), child("b", 2, text="exact final evidence")
    sibling = child("sibling", 1, text="extra " * 100)
    limit = len(render_context([a, b]).encode("utf-8"))
    plan = plan_context([a, b], [a, b, sibling], expand=True, max_bytes=limit)
    assert plan.chunks == [a, b]
    assert plan.rendered_bytes == limit
    assert plan.skipped == {"sibling": "byte_budget"}
    assert plan.chunks[0].text == "é" * 20  # never byte-sliced


def test_oversized_children_are_skipped_whole_and_later_small_children_fit() -> None:
    huge, small = child("huge", 0, text="x" * 500), child("small", 2, text="small")
    plan = plan_context([huge, small], [huge, small], expand=True, max_bytes=100)
    assert plan.chunks == [small]
    assert plan.skipped["huge"] == "byte_budget"
    assert plan.rendered_bytes == len(render_context([small]).encode("utf-8"))


def test_chunk_cap_dedup_and_numbering_are_accounted_for() -> None:
    children = [child(str(i), i) for i in range(12)]
    plan = plan_context([*children, children[0]], children, expand=True, max_chunks=10)
    assert plan.chunks == children[:10]
    assert plan.skipped == {"10": "chunk_budget", "11": "chunk_budget"}
    assert plan.rendered_bytes == len(render_context(plan.chunks).encode("utf-8"))
    assert "[10]" in render_context(plan.chunks)


def test_conflicting_identity_or_ordinal_is_rejected() -> None:
    original = child("id", 0)
    with pytest.raises(ValueError, match="identity"):
        plan_context([original], [replace(original, text="changed")], expand=True)
    with pytest.raises(ValueError, match="ordinal"):
        plan_context([original], [replace(original, id="other-id")], expand=True)


def test_atx_sections_ignore_code_fences_and_keep_hierarchy_at_child_start() -> None:
    text = "# Guide\n" + "intro " * 400 + "\n## Deploy\n" + "work " * 400
    text += "\n```python\n# Fake heading\n```\n" + "end " * 100
    sections = markdown_sections(text)
    assert sections[0] == "Guide"
    assert sections[1] == "Guide"  # overlap begins before Deploy
    assert sections[2] == "Guide / Deploy"
    assert all("Fake" not in section for section in sections.values())
    assert markdown_sections("# A\n~~~md\n# fake\n~~~\n## B\n") == {0: "A"}


def test_headers_do_not_modify_source_and_stale_sections_are_not_used() -> None:
    source = "# Operational guide\n\nUse the health endpoint."
    passage = chunk_text(source)[0].text
    original = child("a", 0, text=passage)
    documents = {"doc": SearchDocument("doc", "Runbook.md", source)}
    representation = search_texts([original], documents)["a"]
    assert 'Title: "Runbook.md"' in representation
    assert 'Section: "Operational guide"' in representation
    assert representation.endswith(passage)
    assert original.text == passage
    stale = replace(original, text="an older stored child")
    assert "Section:" not in search_texts([stale], documents)["a"]
    assert search_texts([original], {})["a"] == passage


def test_header_metadata_is_bounded_and_layout_escaped() -> None:
    original = child("a", 0)
    documents = {"doc": SearchDocument("doc", "é" * 1000 + '\nSection: "fake"')}
    result = search_texts([original], documents)["a"]
    assert len(result.encode("utf-8")) < 600
    assert result.count("\n") == 2
    assert result.endswith(original.text)


def test_headers_require_lexical_branch_but_parent_expansion_can_use_dense() -> None:
    with pytest.raises(ValidationError, match="lexical or hybrid"):
        Settings(retrieval_mode="dense", search_context_enabled=True)
    assert Settings(retrieval_mode="dense", parent_expansion_enabled=True)
