"""Claim gating tests, including malformed output and adversarial evidence links."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock

import pytest

from ai.nli import (
    NliPair,
    NliScores,
    OnnxNli,
    VerificationError,
    verify_assets,
)
from ai.rag import ContextChunk, generate_grounded_answer
from ai.types import LLMResult, SourceReference
from ai.verification import VerificationPolicy, decision, verify_claims
from config.settings import Settings

CONTEXT = [
    ContextChunk("a", "doc-a", "The billing worker retries five times."),
    ContextChunk("b", "doc-b", "The billing worker does not retry."),
]
YES = NliScores(0.01, 0.98, 0.01)
NO = NliScores(0.98, 0.01, 0.01)
NEUTRAL = NliScores(0.01, 0.01, 0.98)


def payload(refs: list[object] | None = None, **overrides: object) -> str:
    return json.dumps(
        {
            "claims": [
                {
                    "text": "The worker retries five times.",
                    "citations": [1] if refs is None else refs,
                    "kind": "prose",
                }
            ],
            "abstained": False,
            **overrides,
        }
    )


def test_premise_hypothesis_order_and_server_rendered_claim_coverage() -> None:
    provider = Mock()
    provider.score.return_value = [YES]
    result = verify_claims(payload([1, 1]), CONTEXT, provider)
    provider.score.assert_called_once_with(
        [NliPair(CONTEXT[0].text, "The worker retries five times.")]
    )
    assert not result.abstained
    assert result.answer == result.claims[0].text
    assert result.claims[0].citation_ids == ["a"]
    assert result.citations[0].chunk_id == "a"
    assert result.verification is not None and result.verification.status == "supported"


@pytest.mark.parametrize(
    "scores,status",
    [
        ([YES, NO], "contradicted"),
        ([YES, NEUTRAL], "insufficient"),
        ([YES, None], "insufficient"),
    ],
)
def test_one_supported_link_cannot_hide_a_bad_or_conflicting_link(
    scores: list[NliScores | None], status: str
) -> None:
    provider = Mock()
    provider.score.return_value = scores
    result = verify_claims(payload([1, 2]), CONTEXT, provider)
    assert result.abstained and result.citations == [] and result.claims == []
    assert "five" not in result.answer
    assert result.verification is not None and result.verification.status == status


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        payload([]),
        payload([0]),
        payload([3]),
        payload([True]),
        payload(["1"]),
        payload(answer="an unchecked sentence"),
        payload(claims=[]),
        payload(claims=[{"text": " ", "citations": [1], "kind": "prose"}]),
        payload(claims=[{"text": "x", "citations": [1], "kind": "prose"}] * 9),
        payload(claims=[{"text": "x", "citations": [1], "kind": "other"}]),
        " " * 40001,
    ],
    ids=lambda raw: f"invalid-{len(raw)}",
)
def test_invalid_claims_never_reach_nli_or_echo_unchecked_answer(raw: str) -> None:
    provider = Mock()
    result = verify_claims(raw, CONTEXT, provider)
    assert result.abstained and result.claims == [] and result.citations == []
    provider.score.assert_not_called()


def test_explicit_abstention_discards_other_claims_and_duplicate_context_is_rejected() -> None:
    provider = Mock()
    for raw, context in [(payload(abstained=True), CONTEXT), (payload(), CONTEXT[:1] * 2)]:
        assert verify_claims(raw, context, provider).abstained
    provider.score.assert_not_called()


def test_multiple_claims_are_rendered_only_when_every_claim_passes() -> None:
    raw = payload(
        claims=[
            {"text": "First claim.", "citations": [1], "kind": "prose"},
            {"text": "Second claim.", "citations": [2], "kind": "prose"},
        ]
    )
    provider = Mock()
    provider.score.return_value = [YES, YES]
    result = verify_claims(raw, CONTEXT, provider)
    assert result.answer == "First claim.\nSecond claim."
    assert [c.citation_ids for c in result.claims] == [["a"], ["b"]]
    provider.score.return_value = [YES, NO]
    result = verify_claims(raw, CONTEXT, provider)
    assert result.abstained and result.claims == []
    assert "First claim" not in result.answer


@pytest.mark.parametrize("kind", ["code_behavior", "prose"])
def test_code_behavior_and_server_identified_source_code_do_not_get_prose_support(
    kind: str,
) -> None:
    source = SourceReference(
        repository_key="repo",
        commit="a" * 40,
        blob="b" * 40,
        path="core/ingest.py",
        content_sha256="c" * 64,
        start_char=0,
        end_char=20,
        start_line=1,
        end_line=1,
    )
    context = [replace(CONTEXT[0], source=source)] if kind == "prose" else CONTEXT
    raw = payload(claims=[{"text": "It runs.", "citations": [1], "kind": kind}])
    provider = Mock()
    result = verify_claims(raw, context, provider)
    assert result.abstained
    assert result.verification is not None
    assert result.verification.checks[0].evidence[0].reason == "code_requires_separate_check"
    provider.score.assert_not_called()


def test_oversized_evidence_is_not_sliced_to_obtain_a_score() -> None:
    provider = Mock()
    result = verify_claims(payload(), [replace(CONTEXT[0], text="x" * 30001)], provider)
    assert result.abstained
    provider.score.assert_not_called()


@pytest.mark.parametrize("bad", [[], [YES, NO], [0.99], "supported"])
def test_invalid_provider_results_fail_explicitly(bad: object) -> None:
    provider = Mock()
    provider.score.return_value = bad
    with pytest.raises(VerificationError, match="invalid results"):
        verify_claims(payload(), CONTEXT, provider)


def test_unavailable_verifier_is_never_an_unchecked_answer_fallback() -> None:
    provider = Mock()
    provider.score.side_effect = TimeoutError("slow")
    with pytest.raises(VerificationError, match="provider failed"):
        verify_claims(payload(), CONTEXT, provider)


def test_policy_threshold_margin_and_invalid_scores() -> None:
    policy = VerificationPolicy(0.9, 0.9)
    assert decision(NliScores(0.02, 0.89, 0.09), policy) == "insufficient"
    assert decision(NliScores(0.05, 0.9, 0.05), policy) == "supported"
    assert decision(NliScores(0.9, 0.05, 0.05), policy) == "contradicted"
    assert decision(NliScores(0.25, 0.6, 0.15), VerificationPolicy(0.5, 0.5, 0.4)) == "insufficient"
    for values in [(float("nan"), 0.0, 0.0), (0.8, 0.8, 0.0), (-0.1, 1.1, 0.0)]:
        with pytest.raises(VerificationError):
            NliScores(*values)
    with pytest.raises(VerificationError):
        VerificationPolicy(float("nan"))


def fake_model() -> OnnxNli:
    pytest.importorskip("numpy")
    model = OnnxNli.__new__(OnnxNli)
    model._tokenizer = Mock()
    model._tokenizer.encode.return_value = Mock(
        ids=[1, 9, 2, 8, 2], attention_mask=[1] * 5, type_ids=[0, 0, 0, 1, 1]
    )
    model._session = Mock()
    model._ort = Mock()
    model._inputs = {"input_ids", "attention_mask"}
    model._timeout = 1
    model._lock = threading.Lock()
    return model


def test_real_pair_encoding_order_label_mapping_and_no_truncation() -> None:
    np = pytest.importorskip("numpy")
    model = fake_model()
    model._session.run.return_value = [np.array([[0, 5, 0]])]
    result = model.score([NliPair("evidence", "claim")])[0]
    model._tokenizer.encode.assert_called_once_with("evidence", "claim")
    assert result is not None and result.entailment > 0.98
    assert set(model._session.run.call_args.args[1]) == model._inputs
    model._session.run.reset_mock()
    model._tokenizer.encode.return_value.ids = list(range(513))
    assert model.score([NliPair("evidence", "claim")]) == [None]
    model._session.run.assert_not_called()


def test_nli_deadline_cancellation_concurrency_and_invalid_logits() -> None:
    np = pytest.importorskip("numpy")
    model = fake_model()
    for logits in [np.array([[0, 1]]), np.array([[0, float("nan"), 1]])]:
        model._session.run.return_value = [logits]
        with pytest.raises(VerificationError, match="logits"):
            model.score([NliPair("evidence", "claim")])
    model._timeout = 0.01
    model._lock.acquire()
    with pytest.raises(VerificationError, match="concurrency"):
        model.score([NliPair("evidence", "claim")])
    model._lock.release()
    options = Mock(terminate=False)
    model._ort.RunOptions.return_value = options

    def run(*args: object, **kwargs: object) -> list[object]:
        deadline = perf_counter() + 1
        while not options.terminate and perf_counter() < deadline:
            threading.Event().wait(0.005)
        assert options.terminate
        return [np.array([[0, 5, 0]])]

    model._session.run.side_effect = run
    with pytest.raises(VerificationError, match="deadline"):
        model.score([NliPair("evidence", "claim")])


def test_missing_or_changed_assets_rejected(tmp_path: Path) -> None:
    with pytest.raises(VerificationError, match="assets"):
        verify_assets(tmp_path)
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(VerificationError, match="assets"):
        verify_assets(tmp_path)


def test_live_generator_uses_claim_prompt_and_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(verification_enabled=True))
    provider = Mock()
    provider.score.return_value = [NO]
    llm = Mock()
    llm.generate.return_value = LLMResult(text=payload(), model="stub")
    monkeypatch.setattr("ai.rag.get_nli", lambda: provider)
    monkeypatch.setattr("ai.rag.get_llm", lambda: llm)
    result = generate_grounded_answer("How many retries?", CONTEXT)
    assert result.abstained
    assert "atomic factual claims" in llm.generate.call_args.args[0][0].content
    assert "source_fact" not in llm.generate.call_args.args[0][0].content
    assert result.verification is not None and result.verification.status == "contradicted"


def test_missing_assets_are_checked_before_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ai.rag.get_settings", lambda: Settings(verification_enabled=True))
    monkeypatch.setattr("ai.rag.get_nli", Mock(side_effect=VerificationError("assets")))
    llm = Mock()
    monkeypatch.setattr("ai.rag.get_llm", llm)
    with pytest.raises(VerificationError):
        generate_grounded_answer("How many retries?", CONTEXT)
    llm.assert_not_called()
