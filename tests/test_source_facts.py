"""Static source facts must never promote arbitrary code behavior or execute source."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from ai.rag import ContextChunk, generate_grounded_answer
from ai.retrieval import RetrievalCapacityError
from ai.source_facts import (
    PythonSourceIndex,
    SourceFactIntegrityError,
    SourceFactsUnavailable,
)
from ai.types import LLMResult, SourceReference
from ai.verification import verify_claims
from config.settings import Settings
from core.repository_snapshot import blob_hash, text_hash


def reference(text: str, *, start: int = 0, end: int | None = None) -> SourceReference:
    end = len(text) if end is None else end
    return SourceReference(
        repository_key="unit",
        commit="a" * 40,
        blob=blob_hash(text),
        path="src/café.py",
        content_sha256=text_hash(text),
        start_char=start,
        end_char=end,
        start_line=text.count("\n", 0, start) + 1,
        end_line=text.count("\n", 0, end - 1) + 1,
    )


def context(text: str) -> ContextChunk:
    ref = reference(text)
    return ContextChunk(
        "chunk-a",
        "doc-a",
        text,
        source=ref,
        source_facts=PythonSourceIndex(text).facts_for("chunk-a", ref),
    )


def claim(fact_id: str, **extra: object) -> str:
    return json.dumps(
        {
            "claims": [{"kind": "source_fact", "fact_id": fact_id, "citations": [1], **extra}],
            "abstained": False,
        }
    )


def test_direct_definitions_methods_async_and_parameter_alignment() -> None:
    text = (
        "def top(required, a=2, /, b=False, *, mandatory, label='café', missing=None):\n"
        "    return 1\n"
        "class Client:\n"
        "    @decorator\n"
        "    async def fetch(self, count=-3, *, wait=0.25): return 'été'\n"
        "    class Nested:\n"
        "        pass\n"
    )
    ctx = context(text)
    definitions = [f for f in ctx.source_facts if f.operation == "python_definition"]
    assert {f.symbol for f in definitions} == {"top", "Client", "Client.fetch", "Client.Nested"}
    defaults = {(f.symbol, f.parameter): f for f in ctx.source_facts if f.parameter is not None}
    assert set(defaults) == {
        ("top", "a"),
        ("top", "b"),
        ("top", "label"),
        ("top", "missing"),
        ("Client.fetch", "count"),
        ("Client.fetch", "wait"),
    }
    assert "False" in defaults[("top", "b")].text
    assert "None" in defaults[("top", "missing")].text
    assert "-3" in defaults[("Client.fetch", "count")].text
    method = next(f for f in definitions if f.symbol == "Client.fetch")
    assert method.source.start_line == 4 and method.source.end_line == 5
    assert "async function definition" in method.text


@pytest.mark.parametrize("prefix,newline", [("", "\n"), ("\ufeff", "\r\n")])
def test_unicode_byte_columns_bom_and_original_source_spans(prefix: str, newline: str) -> None:
    text = prefix + newline.join(["# café", "def été(a='é'): return '🎉'", ""])
    ctx = context(text)
    for fact in ctx.source_facts:
        raw = text[fact.source.start_char : fact.source.end_char]
        assert raw == "def été(a='é'): return '🎉'"
        assert fact.source.start_line == fact.source.end_line == 2


def test_partial_definition_or_wrong_source_cannot_establish_a_fact() -> None:
    text = "def work(a=5):\n    return a\n"
    index = PythonSourceIndex(text)
    assert index.facts_for("id", reference(text, end=text.index("\n") + 1)) == ()
    assert index.facts_for("id", reference(text, start=text.index("    "))) == ()
    with pytest.raises(SourceFactIntegrityError):
        index.facts_for("id", reference(text).model_copy(update={"content_sha256": "0" * 64}))


def test_ambiguous_names_conditional_and_nested_local_definitions_are_not_catalogued() -> None:
    text = (
        "def repeated(): pass\ndef repeated(): pass\n"
        "class A:\n    def method(self): pass\n"
        "class A:\n    def other(self): pass\n"
        "if True:\n    def conditional(): pass\n"
        "def outer():\n    def inner(): pass\n"
    )
    assert {f.symbol for f in context(text).source_facts} == {"outer"}


def test_computed_mutable_and_nonfinite_defaults_are_not_evaluated(tmp_path: Path) -> None:
    marker = tmp_path / "must-not-exist"
    text = (
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('executed')\n"
        "def f(a=compute(), b=[1, 2], c=1e999, d=..., e=b'x', f=1+2, *, valid=+4): pass\n"
    )
    facts = context(text).source_facts
    assert {f.parameter for f in facts if f.parameter is not None} == {"valid"}
    assert not marker.exists()


@pytest.mark.parametrize(
    "text",
    [
        "def broken(",
        "x='" + "x" * 200001 + "'",
        "def f(): pass\r",
        "\n".join(f"def f{i}(): pass" for i in range(257)),
        "a = [" + ",".join("1" for _ in range(10001)) + "]",
    ],
    ids=["syntax", "bytes", "bare-cr", "definitions", "nodes"],
)
def test_parser_and_catalogue_limits_are_explicit(text: str) -> None:
    with pytest.raises(SourceFactsUnavailable):
        PythonSourceIndex(text)


def test_catalogue_has_a_bound_and_never_promotes_truncated_literal_values() -> None:
    text = "def f(" + ",".join(f"a{i}={i}" for i in range(33)) + "): pass\n"
    with pytest.raises(SourceFactsUnavailable, match="count"):
        context(text)
    assert all(
        f.parameter is None for f in context("def f(a='" + "x" * 161 + "'): pass\n").source_facts
    )


def test_selected_fact_text_is_server_rendered_without_nli_scoring() -> None:
    ctx = context("def retry(attempts=5): return attempts\n")
    fact = next(f for f in ctx.source_facts if f.parameter == "attempts")
    provider = Mock()
    result = verify_claims(claim(fact.id), [ctx], provider)
    assert not result.abstained and result.answer == fact.text
    assert result.claims[0].source_fact == fact
    assert result.citations[0].source == ctx.source
    assert result.verification is not None and result.verification.method == "claim-evidence-v2"
    assert result.verification.checks[0].evidence[0].reason == "python_literal_default"
    provider.score.assert_not_called()


def test_forged_ids_extra_assertions_and_wrong_citation_do_not_pass() -> None:
    ctx = context("def f(a=1): pass\n")
    provider = Mock()
    fact = ctx.source_facts[0]
    other = replace(ctx, chunk_id="foreign", source_facts=())
    for raw, chunks in [
        (claim("sf_" + "0" * 64), [ctx]),
        (claim(fact.id, text="It always succeeds."), [ctx]),
        (claim(fact.id, citations=[1, 2]), [ctx, other]),
        (claim(fact.id), [other, ctx]),
        (claim(fact.id), [replace(ctx, source=None)]),
        (
            json.dumps({"claims": [{"fact_id": fact.id, "citations": [1]}], "abstained": False}),
            [ctx],
        ),
    ]:
        result = verify_claims(raw, chunks, provider)
        assert result.abstained and result.claims == [] and result.citations == []
        assert "always succeeds" not in result.answer
    provider.score.assert_not_called()


def test_fact_ids_change_with_commit_chunk_and_source_range() -> None:
    text = "def f(a=1): pass\n"
    ref = reference(text)
    index = PythonSourceIndex(text)
    original = index.facts_for("chunk-a", ref)[0]
    newer_ref = ref.model_copy(update={"commit": "b" * 40})
    newer = index.facts_for("chunk-a", newer_ref)[0]
    other_chunk = index.facts_for("chunk-b", ref)[0]
    assert len({original.id, newer.id, other_chunk.id}) == 3
    ctx = ContextChunk("chunk-a", "doc", text, source=newer_ref, source_facts=(newer,))
    assert verify_claims(claim(original.id), [ctx], Mock()).abstained


def test_prompt_exposes_catalogue_and_enforces_budget_before_model_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = context("def f(a=1): pass\n")
    fact = ctx.source_facts[0]
    llm = Mock()
    llm.generate.return_value = LLMResult(text=claim(fact.id), model="stub")
    provider = Mock()
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(verification_enabled=True))
    monkeypatch.setattr("ai.rag.get_nli", lambda: provider)
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    assert not generate_grounded_answer("Where is f defined?", [ctx]).abstained
    assert fact.id in llm.generate.call_args.args[0][1].content
    system, user = llm.generate.call_args.args[0]
    assert '"answer": string' not in system.content
    catalogue = json.loads(
        user.content.split("Server source-fact catalogue (syntax only):\n")[1].split(
            "\n\nQuestion:"
        )[0]
    )
    assert catalogue[0]["claim"] == {"kind": "source_fact", "fact_id": fact.id, "citations": [1]}
    provider.score.assert_not_called()
    llm.reset_mock()
    with pytest.raises(RetrievalCapacityError, match="catalogue"):
        generate_grounded_answer("Where?", [replace(ctx, source_facts=(fact,) * 33)])
    llm.generate.assert_not_called()
