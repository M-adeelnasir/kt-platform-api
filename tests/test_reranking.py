"""Candidate boundaries, complete token windows, bounded inference, and asset integrity."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from ai.reranker import (
    MODEL_FILES,
    SPECS,
    OnnxCrossEncoder,
    RerankingError,
    RerankLimits,
    _OnnxRuntimeModel,
    _OpenVinoModel,
    file_sha256,
    rerank_candidates,
    token_windows,
    verify_assets,
)
from config.settings import Settings
from vector.client import VectorMatch


def test_windows_cover_every_token_without_redundant_tail() -> None:
    tokens = list(range(20))
    windows = token_windows(tokens, size=8, overlap=2, max_windows=3)
    assert windows == [tokens[:8], tokens[6:14], tokens[12:20]]
    assert set().union(*map(set, windows)) == set(tokens)
    assert token_windows([], size=8, overlap=2, max_windows=1) == [[]]
    with pytest.raises(RerankingError, match="window budget"):
        token_windows(tokens, size=8, overlap=2, max_windows=2)


def test_scoped_texts_only_and_stable_ties_preserve_candidate_identity() -> None:
    candidates = [VectorMatch(i, 0.02, {"source": i}) for i in ("foreign", "b", "a")]
    provider = Mock()
    provider.score.return_value = [4.0, 4.0]
    texts = {"a": "full A text", "b": "full B text"}
    result = rerank_candidates("question", candidates, texts, provider, top_k=2)
    provider.score.assert_called_once_with("question", ["full B text", "full A text"])
    assert [m.id for m in result] == ["b", "a"]
    assert result[0].metadata["pre_rerank_score"] == 0.02
    assert result[0].metadata["rerank_input_rank"] == 1
    assert result[0].metadata["retrieval_score_type"] == "cross_encoder_logit"
    result[0].metadata["source"] = "mutated"
    assert candidates[1].metadata["source"] == "b"


@pytest.mark.parametrize("scores", [[float("nan")], [float("inf")], [True], [], [1, 2], None])
def test_invalid_scores_fail_closed(scores: object) -> None:
    provider = Mock()
    provider.score.return_value = scores
    with pytest.raises(RerankingError, match="invalid scores"):
        rerank_candidates("q", [VectorMatch("a", 1, {})], {"a": "text"}, provider, top_k=1)


def test_empty_scope_never_calls_model_and_duplicate_ids_rejected() -> None:
    provider = Mock()
    candidate = VectorMatch("a", 1, {})
    assert rerank_candidates("q", [candidate], {}, provider, top_k=1) == []
    with pytest.raises(RerankingError, match="duplicate"):
        rerank_candidates("q", [candidate, candidate], {"a": "text"}, provider, top_k=1)
    provider.score.assert_not_called()


def test_provider_failure_has_explicit_reranking_error() -> None:
    provider = Mock()
    provider.score.side_effect = TimeoutError("slow")
    with pytest.raises(RerankingError, match="provider failed"):
        rerank_candidates("q", [VectorMatch("a", 1, {})], {"a": "text"}, provider, top_k=1)


def test_assets_reject_tampering_wrong_revision_and_unexpected_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes = {}
    for name in MODEL_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
        hashes[name] = file_sha256(path)
    real = SPECS["gte-modernbert-base"]
    manifest = {"model_id": real.model_id, "revision": real.revision, "files": hashes}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    # A self-consistent manifest cannot vouch for weights that were never reviewed.
    with pytest.raises(RerankingError):
        verify_assets(tmp_path)
    spec = replace(real, model_sha256=hashes["onnx/model.onnx"])
    monkeypatch.setitem(SPECS, spec.name, spec)
    assert verify_assets(tmp_path) == (spec, hashes)
    for key, value in [("revision", "moving-main"), ("files", {"../outside": "hash"})]:
        manifest_path.write_text(json.dumps({**manifest, key: value}), encoding="utf-8")
        with pytest.raises(RerankingError, match="missing or invalid"):
            verify_assets(tmp_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("changed", encoding="utf-8")
    with pytest.raises(RerankingError):
        verify_assets(tmp_path)


def fake_runtime(model: OnnxCrossEncoder) -> _OnnxRuntimeModel:
    assert isinstance(model._model, _OnnxRuntimeModel)
    return model._model


def fake_encoder() -> OnnxCrossEncoder:
    pytest.importorskip("numpy")
    model = OnnxCrossEncoder.__new__(OnnxCrossEncoder)
    model.limits = RerankLimits()
    model._cls, model._sep, model._pad = 101, 102, 0
    model._tokenizer = Mock()
    model._tokenizer.encode.side_effect = lambda text, **kw: Mock(
        ids={
            "query": [7, 8],
            "long": list(range(200, 800)),
            "short": [9],
        }[text]
    )
    runtime = _OnnxRuntimeModel.__new__(_OnnxRuntimeModel)
    runtime._ort, runtime._session = Mock(), Mock()
    model._model = runtime
    model._statistics = threading.local()
    model._lock = threading.Lock()
    return model


def test_pair_construction_padding_and_late_window_max_aggregation() -> None:
    np = pytest.importorskip("numpy")
    model = fake_encoder()
    model.limits = replace(model.limits, batch_size=8)
    session = fake_runtime(model)._session
    assert isinstance(session, Mock)
    session.run.return_value = [np.array([[1.0], [9.0], [3.0]])]
    assert model.score("query", ["long", "short"]) == [9.0, 3.0]
    assert model.window_counts == (2, 1)
    feeds = session.run.call_args.args[1]
    assert feeds["input_ids"].shape == (3, 512)
    assert list(feeds["input_ids"][0, :5]) == [101, 7, 8, 102, 200]
    assert list(feeds["token_type_ids"][0, :5]) == [0, 0, 0, 0, 1]
    # Last document token reaches the second window; nothing is silently truncated.
    assert 799 in feeds["input_ids"][1]
    assert list(feeds["attention_mask"][2, :7]) == [1, 1, 1, 1, 1, 1, 0]
    assert list(feeds["input_ids"][2, :7]) == [101, 7, 8, 102, 9, 102, 0]


@pytest.mark.parametrize("case", ["query", "characters", "windows", "deadline", "logits"])
def test_inference_limits_fail_without_partial_results(case: str) -> None:
    np = pytest.importorskip("numpy")
    model = fake_encoder()
    session = fake_runtime(model)._session
    assert isinstance(session, Mock)
    session.run.return_value = [np.array([[float("nan")]])]
    if case == "query":
        model.limits = replace(model.limits, max_query_tokens=1)
    elif case == "characters":
        model.limits = replace(model.limits, max_document_characters=2)
    elif case == "windows":
        model.limits = replace(model.limits, max_windows_per_document=1)
    with pytest.raises(RerankingError):
        model._score("query", ["long"], perf_counter() + (-1 if case == "deadline" else 10))
    if case != "logits":
        session.run.assert_not_called()


def test_concurrency_wait_obeys_deadline() -> None:
    model = fake_encoder()
    model.limits = replace(model.limits, timeout_seconds=0.01)
    model._lock.acquire()
    try:
        with pytest.raises(RerankingError, match="concurrency wait"):
            model.score("query", ["short"])
    finally:
        model._lock.release()


def test_slow_inference_requests_cancellation_and_returns_no_partial_scores() -> None:
    np = pytest.importorskip("numpy")
    model = fake_encoder()
    model.limits = replace(model.limits, timeout_seconds=0.01)
    session = fake_runtime(model)._session
    assert isinstance(session, Mock)
    options = Mock(terminate=False)
    fake_runtime(model)._ort.RunOptions = Mock(return_value=options)

    def run(*args: object, **kwargs: object) -> list[object]:
        # Bound the test itself even if cancellation never fires.
        deadline = perf_counter() + 1
        while not options.terminate and perf_counter() < deadline:
            threading.Event().wait(0.005)
        assert options.terminate
        return [np.array([[2.0]])]

    session.run.side_effect = run
    with pytest.raises(RerankingError, match="deadline"):
        model.score("query", ["short"])


def test_long_context_model_reads_a_passage_whole_without_token_types() -> None:
    np = pytest.importorskip("numpy")
    model = fake_encoder()
    model.spec = SPECS["gte-modernbert-base"]
    session = fake_runtime(model)._session
    session.run.return_value = [np.array([[2.0]])]
    assert model.score("query", ["long"]) == [2.0]
    feeds = session.run.call_args.args[1]
    assert set(feeds) == {"input_ids", "attention_mask"}
    assert feeds["input_ids"].shape == (1, 605)


def test_openvino_import_sends_no_telemetry() -> None:
    pytest.importorskip("tokenizers")
    code = (
        "import sys; from pathlib import Path; from ai.reranker import _OpenVinoModel\n"
        "try: _OpenVinoModel(Path('missing.onnx'), 1)\n"
        "except ImportError: sys.exit(3)\n"
        "except Exception: pass\n"
        "assert not any(n.startswith('openvino_telemetry.') for n in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if done.returncode == 3:
        pytest.skip("openvino is not installed")
    assert done.returncode == 0, done.stderr


def test_openvino_deadline_cancels_the_request() -> None:
    model = _OpenVinoModel.__new__(_OpenVinoModel)
    model._request = Mock()
    model._request.wait_for.return_value = False
    with pytest.raises(RerankingError, match="deadline"):
        model.run({}, 0.5)
    model._request.wait_for.assert_called_once_with(500)
    model._request.cancel.assert_called_once()


def test_hybrid_configuration_rejects_insufficient_candidate_branch_budget() -> None:
    with pytest.raises(ValidationError, match="branch budget"):
        Settings(retrieval_mode="hybrid", rerank_enabled=True, retrieval_candidate_k=9)
