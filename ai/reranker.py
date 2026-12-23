"""Bounded, offline cross-encoder inference and candidate-preserving reranking.

Optional runtime/tokenizer imports occur only when an enabled provider is constructed.
Model files are installed explicitly; serving never downloads or executes repo code.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import Any, Literal, Protocol, cast

from vector.client import VectorMatch

logger = logging.getLogger(__name__)
MODEL_FILES = ("config.json", "tokenizer.json", "onnx/model.onnx")
Runtime = Literal["onnxruntime", "openvino"]


@dataclass(frozen=True)
class RerankerSpec:
    """One reviewed model. All share the [CLS] query [SEP] passage [SEP] pair layout."""

    name: str
    model_id: str
    revision: str
    model_sha256: str
    model_type: str
    max_tokens: int
    inputs: frozenset[str]


SPECS = {
    spec.name: spec
    for spec in (
        RerankerSpec(
            "gte-modernbert-base",
            "Alibaba-NLP/gte-reranker-modernbert-base",
            "f7481e6055501a30fb19d090657df9ec1f79ab2c",
            "c6d3226502addbcd4d2cf273802957ebf8a2a6bf94037dcb9b1d95bfc01e5d93",
            "modernbert",
            8192,
            frozenset({"input_ids", "attention_mask"}),
        ),
        RerankerSpec(
            "minilm-l6-v2",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            "233902d25c440f23af6f7d6e94d2946bac0bee0a",
            "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
            "bert",
            512,
            frozenset({"input_ids", "attention_mask", "token_type_ids"}),
        ),
    )
}


class RerankingError(RuntimeError):
    """The configured reranking stage could not produce a valid, bounded result."""


class Reranker(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...


@dataclass(frozen=True)
class RerankLimits:
    # Passages are scored longest-with-longest; one at a time avoids padding cost on CPU.
    batch_size: int = 1
    timeout_seconds: float = 30.0
    max_candidates: int = 40
    max_query_tokens: int = 128
    max_windows_per_document: int = 16
    max_document_characters: int = 30000
    max_query_characters: int = 4000
    window_overlap: int = 64

    def __post_init__(self) -> None:
        positive = (
            self.batch_size,
            self.max_candidates,
            self.max_query_tokens,
            self.max_windows_per_document,
            self.max_document_characters,
            self.max_query_characters,
        )
        if (
            any(type(value) is not int or value < 1 for value in positive)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
            or self.max_query_tokens > 128
            or type(self.window_overlap) is not int
            or not 0 <= self.window_overlap < 381
        ):
            raise RerankingError("invalid reranker runtime limits")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_assets(directory: Path) -> tuple[RerankerSpec, dict[str, str]]:
    """Match a local manifest to a reviewed model without trusting its filenames."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        identity = (manifest["model_id"], manifest["revision"])
        spec = next((s for s in SPECS.values() if (s.model_id, s.revision) == identity), None)
        if spec is None:
            raise ValueError("unexpected model identity")
        hashes = manifest["files"]
        if set(hashes) != set(MODEL_FILES):
            raise ValueError("unexpected model file set")
        for name in MODEL_FILES:
            if file_sha256(directory / name) != hashes[name]:
                raise ValueError(f"model asset hash mismatch: {name}")
        if hashes["onnx/model.onnx"] != spec.model_sha256:
            raise ValueError("model weights differ from the reviewed artifact")
        return spec, {name: str(hashes[name]) for name in MODEL_FILES}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RerankingError(
            "reranker assets are missing or invalid; run scripts.prepare_reranker"
        ) from exc


def token_windows(
    tokens: Sequence[int], *, size: int, overlap: int, max_windows: int
) -> list[list[int]]:
    if size < 1 or overlap < 0 or overlap >= size or max_windows < 1:
        raise RerankingError("invalid passage window limits")
    if not tokens:
        return [[]]
    windows = []
    for start in range(0, len(tokens), size - overlap):
        windows.append(list(tokens[start : start + size]))
        if len(windows) > max_windows:
            raise RerankingError("passage exceeds reranking window budget")
        if start + size >= len(tokens):
            break
    return windows


def rerank_candidates(
    query: str,
    candidates: Sequence[VectorMatch],
    texts: Mapping[str, str],
    reranker: Reranker,
    *,
    top_k: int,
) -> list[VectorMatch]:
    if type(top_k) is not int or top_k < 1:
        raise RerankingError("top_k must be a positive integer")
    if len({c.id for c in candidates}) != len(candidates):
        raise RerankingError("duplicate reranking candidate IDs")
    # Missing/deleted/unauthorized IDs are discarded before any text reaches the model.
    eligible = [c for c in candidates if c.id in texts]
    if not eligible:
        return []
    try:
        scores = reranker.score(query, [texts[c.id] for c in eligible])
    except RerankingError:
        raise
    except Exception as exc:
        raise RerankingError("reranker provider failed") from exc
    if (
        not isinstance(scores, list)
        or len(scores) != len(eligible)
        or any(type(s) not in (int, float) or not math.isfinite(s) for s in scores)
    ):
        raise RerankingError("reranker returned invalid scores")
    order = sorted(range(len(eligible)), key=lambda i: (-scores[i], i))[:top_k]
    return [
        VectorMatch(
            eligible[i].id,
            float(scores[i]),
            {
                **eligible[i].metadata,
                "retrieval_score_type": "cross_encoder_logit",
                "pre_rerank_score": eligible[i].score,
                "rerank_input_rank": i + 1,
            },
        )
        for i in order
    ]


class _OnnxRuntimeModel:
    def __init__(self, path: Path, threads: int) -> None:
        import onnxruntime as ort

        self._ort = ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = frozenset(i.name for i in self._session.get_inputs())

    def run(self, feeds: dict[str, Any], timeout_seconds: float) -> Any:
        options = self._ort.RunOptions()
        timer = threading.Timer(
            timeout_seconds, lambda opts=options: setattr(opts, "terminate", True)
        )
        timer.daemon = True
        timer.start()
        try:
            return self._session.run(None, feeds, run_options=options)[0]
        finally:
            timer.cancel()


class _OpenVinoModel:
    def __init__(self, path: Path, threads: int) -> None:
        # Importing OpenVINO reports usage to Google Analytics unless its telemetry package is
        # missing; it then uses a bundled no-op. Serving must not contact third parties.
        sys.modules.setdefault("openvino_telemetry", cast(ModuleType, None))
        import openvino  # type: ignore[import-untyped, unused-ignore]

        compiled = openvino.Core().compile_model(
            str(path),
            "CPU",
            {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": threads},
        )
        self._request = compiled.create_infer_request()
        self._output = compiled.output(0)
        self.inputs = frozenset(name for i in compiled.inputs for name in i.names)

    def run(self, feeds: dict[str, Any], timeout_seconds: float) -> Any:
        self._request.start_async(feeds)
        if not self._request.wait_for(max(1, int(timeout_seconds * 1000))):
            self._request.cancel()
            raise RerankingError("reranker request deadline exceeded")
        return self._request.get_tensor(self._output).data.copy()


class OnnxCrossEncoder:
    spec: RerankerSpec = SPECS["minilm-l6-v2"]

    def __init__(
        self,
        directory: Path,
        *,
        limits: RerankLimits | None = None,
        threads: int = 2,
        runtime: Runtime = "onnxruntime",
    ) -> None:
        self.spec, self.asset_hashes = verify_assets(directory)
        self.limits = limits or RerankLimits()
        if threads < 1 or self.limits.batch_size < 1 or self.limits.timeout_seconds <= 0:
            raise RerankingError("invalid reranker runtime limits")
        try:
            from tokenizers import Tokenizer

            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            if (config.get("model_type"), config.get("max_position_embeddings")) != (
                self.spec.model_type,
                self.spec.max_tokens,
            ):
                raise RerankingError("unexpected cross-encoder architecture or context length")
            path = directory / "onnx/model.onnx"
            self._model: _OnnxRuntimeModel | _OpenVinoModel = (
                _OpenVinoModel(path, threads)
                if runtime == "openvino"
                else _OnnxRuntimeModel(path, threads)
            )
        except ImportError as exc:
            extra = "rerank-openvino" if runtime == "openvino" else "rerank"
            raise RerankingError(f"reranking requires uv sync --extra {extra}") from exc
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        ids = [self._tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]")]
        if any(value is None for value in ids):
            raise RerankingError("tokenizer lacks pair special tokens")
        self._cls, self._sep, self._pad = [int(value) for value in ids if value is not None]
        if self._model.inputs != self.spec.inputs:
            raise RerankingError("unexpected ONNX model inputs")
        # A session/tokenizer is shared across requests; do not interleave timeout cancellation.
        self._lock = threading.Lock()
        self._statistics = threading.local()

    @property
    def window_counts(self) -> tuple[int, ...]:
        """Window counts for the calling thread's most recent scoring plan."""
        return tuple(getattr(self._statistics, "windows", ()))

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        started = perf_counter()
        if not self._lock.acquire(timeout=self.limits.timeout_seconds):
            raise RerankingError("reranker concurrency wait exceeded deadline")
        try:
            return self._score(query, documents, started + self.limits.timeout_seconds)
        except RerankingError:
            raise
        except Exception as exc:
            raise RerankingError("cross-encoder inference failed") from exc
        finally:
            self._lock.release()

    def _score(self, query: str, documents: list[str], deadline: float) -> list[float]:
        import numpy as np

        limits = self.limits
        if len(documents) > limits.max_candidates or len(query) > limits.max_query_characters:
            raise RerankingError("reranking candidate/query budget exceeded")
        query_ids = self._tokenizer.encode(query, add_special_tokens=False).ids
        if len(query_ids) > limits.max_query_tokens:
            raise RerankingError("query exceeds token budget; no truncation was applied")
        prefix = [self._cls, *query_ids, self._sep]
        budget = self.spec.max_tokens - len(prefix) - 1
        pairs: list[tuple[int, list[int], list[int]]] = []
        counts = []
        for document_index, text in enumerate(documents):
            if len(text) > limits.max_document_characters:
                raise RerankingError("document exceeds reranking character budget")
            tokens = self._tokenizer.encode(text, add_special_tokens=False).ids
            windows = token_windows(
                tokens,
                size=budget,
                overlap=limits.window_overlap,
                max_windows=limits.max_windows_per_document,
            )
            counts.append(len(windows))
            for window in windows:
                ids = [*prefix, *window, self._sep]
                pairs.append((document_index, ids, [0] * len(prefix) + [1] * (len(window) + 1)))
        self._statistics.windows = tuple(counts)
        pairs.sort(key=lambda pair: -len(pair[1]))
        scores = [-math.inf] * len(documents)
        for start in range(0, len(pairs), limits.batch_size):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise RerankingError("reranker request deadline exceeded")
            batch = pairs[start : start + limits.batch_size]
            width = max(len(ids) for _, ids, _ in batch)
            input_ids = np.full((len(batch), width), self._pad, dtype=np.int64)
            attention = np.zeros_like(input_ids)
            token_types = np.zeros_like(input_ids)
            for row, (_, ids, types) in enumerate(batch):
                input_ids[row, : len(ids)] = ids
                attention[row, : len(ids)] = 1
                token_types[row, : len(ids)] = types
            feeds = {
                "input_ids": input_ids,
                "attention_mask": attention,
                "token_type_ids": token_types,
            }
            output = self._model.run({name: feeds[name] for name in self.spec.inputs}, remaining)
            values = np.asarray(output)
            if values.shape != (len(batch), 1) or not np.isfinite(values).all():
                raise RerankingError("cross-encoder returned invalid logits")
            for row, (document_index, _, _) in enumerate(batch):
                scores[document_index] = max(scores[document_index], float(values[row, 0]))
        if perf_counter() > deadline:
            raise RerankingError("reranker request deadline exceeded")
        logger.info("reranked %d passages through %d windows", len(documents), len(pairs))
        return scores
