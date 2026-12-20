"""Pinned, offline NLI. Evidence is the premise; generated claim is the hypothesis.

No input truncation or maximum-over-windows support inference: an oversized pair
has no score. Optional ONNX dependencies are imported only at initialization.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

from ai.reranker import file_sha256

MODEL_ID = "cross-encoder/nli-deberta-v3-xsmall"
MODEL_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
MODEL_FILES = {
    "config.json": "8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342",
    "tokenizer.json": "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
    "onnx/model.onnx": "7105da41f625c42eca24e9465ec99150d02a80e644659d7a1daa93a6357155d4",
}
LABELS = {"0": "contradiction", "1": "entailment", "2": "neutral"}


class VerificationError(RuntimeError):
    """Enabled verification is unavailable; never bypass it silently."""


@dataclass(frozen=True)
class NliPair:
    premise: str
    hypothesis: str


@dataclass(frozen=True)
class NliScores:
    contradiction: float
    entailment: float
    neutral: float

    def __post_init__(self) -> None:
        values = (self.contradiction, self.entailment, self.neutral)
        if (
            any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
            or abs(sum(values) - 1) > 1e-5
        ):
            raise VerificationError("invalid NLI score distribution")


class NliProvider(Protocol):
    def score(self, pairs: list[NliPair]) -> list[NliScores | None]: ...


def verify_assets(directory: Path) -> dict[str, str]:
    try:
        for name, expected in MODEL_FILES.items():
            if file_sha256(directory / name) != expected:
                raise ValueError(f"NLI asset mismatch: {name}")
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if (
            config.get("id2label") != LABELS
            or config.get("model_type") != "deberta-v2"
            or config.get("max_position_embeddings") != 512
        ):
            raise ValueError("unexpected NLI label mapping or architecture")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise VerificationError("invalid NLI assets; run scripts.prepare_nli") from exc
    return dict(MODEL_FILES)


class OnnxNli:
    def __init__(self, directory: Path, *, threads: int = 2, timeout_seconds: float = 30.0) -> None:
        self.asset_hashes = verify_assets(directory)
        if not 1 <= threads <= 8 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise VerificationError("invalid NLI runtime limits")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(directory / "onnx/model.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
            self._tokenizer.no_truncation()
            self._tokenizer.no_padding()
            self._ort = ort
        except Exception as exc:
            raise VerificationError(
                "NLI initialization failed; install the verification extra"
            ) from exc
        self._inputs = {i.name for i in self._session.get_inputs()}
        if (
            not {"input_ids", "attention_mask"}
            <= self._inputs
            <= {"input_ids", "attention_mask", "token_type_ids"}
        ):
            raise VerificationError("unexpected NLI model inputs")
        self._timeout = timeout_seconds
        self._lock = threading.Lock()

    def score(self, pairs: list[NliPair]) -> list[NliScores | None]:
        if not pairs:
            return []
        if len(pairs) > 32 or any(
            not p.premise.strip()
            or not p.hypothesis.strip()
            or len(p.premise) > 30000
            or len(p.hypothesis) > 1200
            for p in pairs
        ):
            raise VerificationError("NLI pair budget exceeded")
        deadline = perf_counter() + self._timeout
        if not self._lock.acquire(timeout=self._timeout):
            raise VerificationError("NLI concurrency wait exceeded deadline")
        try:
            return self._score(pairs, deadline)
        except VerificationError:
            raise
        except Exception as exc:
            raise VerificationError("NLI inference failed") from exc
        finally:
            self._lock.release()

    def _score(self, pairs: list[NliPair], deadline: float) -> list[NliScores | None]:
        import numpy as np

        result: list[NliScores | None] = [None] * len(pairs)
        # Serial pairs bound activation memory. Deadline includes queueing and tokenization.
        for i, pair in enumerate(pairs):
            encoding = self._tokenizer.encode(pair.premise, pair.hypothesis)
            if len(encoding.ids) > 512:
                continue
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise VerificationError("NLI request deadline exceeded")
            feed = {
                "input_ids": np.asarray([encoding.ids], dtype=np.int64),
                "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
                "token_type_ids": np.asarray([encoding.type_ids], dtype=np.int64),
            }
            options = self._ort.RunOptions()
            timer = threading.Timer(
                remaining, lambda opts=options: setattr(opts, "terminate", True)
            )
            timer.daemon = True
            timer.start()
            try:
                output = self._session.run(
                    None,
                    {k: v for k, v in feed.items() if k in self._inputs},
                    run_options=options,
                )[0]
            finally:
                timer.cancel()
            logits = np.asarray(output)
            if logits.shape != (1, 3) or not np.isfinite(logits).all():
                raise VerificationError("NLI returned invalid logits")
            values = np.exp(logits[0].astype(np.float64) - np.max(logits[0]))
            values /= values.sum()
            result[i] = NliScores(*(float(v) for v in values))
        if perf_counter() > deadline:
            raise VerificationError("NLI request deadline exceeded")
        return result
