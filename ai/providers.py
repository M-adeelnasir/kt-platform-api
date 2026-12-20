"""Cached provider singletons. Import these everywhere instead of constructing adapters."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock

from ai.embedder import Embedder, build_embedder
from ai.llm import LLMProvider, build_llm_provider
from ai.nli import NliProvider, OnnxNli, VerificationError
from ai.reranker import OnnxCrossEncoder, Reranker, RerankingError, RerankLimits
from config import get_settings


@lru_cache(maxsize=1)
def get_llm() -> LLMProvider:
    return build_llm_provider()


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return build_embedder()


_reranker_creation_lock = Lock()


@lru_cache(maxsize=1)
def _cached_reranker() -> Reranker:
    settings = get_settings()
    try:
        return OnnxCrossEncoder(
            Path(settings.rerank_model_path),
            threads=settings.rerank_threads,
            limits=RerankLimits(
                batch_size=settings.rerank_batch_size,
                max_candidates=settings.rerank_candidate_k,
                timeout_seconds=settings.rerank_timeout_seconds,
            ),
        )
    except RerankingError:
        raise
    except Exception as exc:
        raise RerankingError("reranker initialization failed") from exc


def get_reranker() -> Reranker:
    with _reranker_creation_lock:
        return _cached_reranker()


_nli_creation_lock = Lock()


@lru_cache(maxsize=1)
def _cached_nli() -> NliProvider:
    settings = get_settings()
    try:
        return OnnxNli(
            Path(settings.verification_model_path),
            threads=settings.verification_threads,
            timeout_seconds=settings.verification_timeout_seconds,
        )
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError("NLI initialization failed") from exc


def get_nli() -> NliProvider:
    with _nli_creation_lock:
        return _cached_nli()
