"""Cached provider singletons. Import these everywhere instead of constructing adapters."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Protocol, runtime_checkable

from ai.document_embeddings import DocumentEmbeddingService, EmbeddingError, EmbeddingLimits
from ai.embedder import Embedder, build_embedder
from ai.embedding_cache import EmbeddingCache, EmbeddingIdentity
from ai.lexical_cache import LexicalIndexCache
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


@runtime_checkable
class DocumentIdentityProvider(Protocol):
    def document_identity(self) -> EmbeddingIdentity: ...


@lru_cache(maxsize=1)
def get_document_cache() -> EmbeddingCache:
    settings = get_settings()
    return EmbeddingCache(
        max_entries=settings.embed_cache_max_entries,
        max_bytes=settings.embed_cache_max_bytes,
        ttl_seconds=settings.embed_cache_ttl_seconds,
    )


@lru_cache(maxsize=1)
def get_lexical_cache() -> LexicalIndexCache:
    return LexicalIndexCache(get_settings().lexical_cache_max_chunks)


def document_service(provider: Embedder) -> DocumentEmbeddingService:
    settings = get_settings()
    identity = None
    cache = None
    if settings.embed_cache_enabled:
        if not isinstance(provider, DocumentIdentityProvider):
            raise EmbeddingError("provider does not expose a document embedding identity")
        identity = provider.document_identity
        cache = get_document_cache()
    return DocumentEmbeddingService(
        provider,
        cache=cache,
        identity=identity,
        expected_digest=settings.embed_cache_model_digest if cache is not None else None,
        limits=EmbeddingLimits(
            batch_size=settings.embed_batch_size,
            batch_bytes=settings.embed_batch_bytes,
        ),
    )


_reranker_creation_lock = Lock()


@lru_cache(maxsize=1)
def _cached_reranker() -> Reranker:
    settings = get_settings()
    try:
        return OnnxCrossEncoder(
            Path(settings.rerank_model_path),
            threads=settings.rerank_threads,
            runtime=settings.rerank_runtime,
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
