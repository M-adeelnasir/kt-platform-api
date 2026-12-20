"""Validated document embedding batches and optional scoped reuse, shared by ingestion."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

from ai.embedder import Embedder, Vector, validate_vectors
from ai.embedding_cache import CacheKey, EmbeddingCache, EmbeddingIdentity, EmbeddingScope
from ai.telemetry import count, stage, traced


class EmbeddingError(RuntimeError):
    """Embedding work failed a configured capacity, identity, or provider contract."""


@dataclass(frozen=True)
class EmbeddingLimits:
    batch_size: int = 32
    batch_bytes: int = 65536
    max_inputs: int = 4096
    max_request_bytes: int = 8 * 1024 * 1024

    def __post_init__(self) -> None:
        if (
            any(
                type(v) is not int or v < 1
                for v in (
                    self.batch_size,
                    self.batch_bytes,
                    self.max_inputs,
                    self.max_request_bytes,
                )
            )
            or self.batch_size > 128
            or self.batch_bytes > 1048576
            or self.max_inputs > 4096
        ):
            raise ValueError("invalid embedding request/batch limits")


class DocumentEmbeddingService:
    def __init__(
        self,
        provider: Embedder,
        *,
        limits: EmbeddingLimits | None = None,
        cache: EmbeddingCache | None = None,
        identity: Callable[[], EmbeddingIdentity] | None = None,
        expected_digest: str | None = None,
    ) -> None:
        if cache is not None and (identity is None or expected_digest is None):
            raise EmbeddingError("cached embeddings require a verified artifact pin")
        if type(provider.dim) is not int or not 1 <= provider.dim <= 32768:
            raise EmbeddingError("invalid embedding dimension")
        self.provider, self.cache, self.identity = provider, cache, identity
        self.expected_digest = expected_digest
        self.limits = limits or EmbeddingLimits()

    def _identity(self) -> EmbeddingIdentity:
        assert self.identity is not None
        try:
            value = self.identity()
        except Exception as exc:
            raise EmbeddingError("embedding artifact identity is unavailable") from exc
        if (
            value.artifact_digest != self.expected_digest
            or value.dimensions != self.provider.dim
            or value.task != "document"
            or value.truncate
            or re.fullmatch(r"[0-9a-f]{64}", value.artifact_digest) is None
        ):
            raise EmbeddingError("embedding artifact or input configuration differs from pin")
        return value

    @traced("document_embeddings")
    def embed_documents(self, texts: list[str], *, scope: EmbeddingScope) -> list[Vector]:
        count("input_count", len(texts))
        if not texts:
            return []
        limits = self.limits
        with stage("admission"):
            if len(texts) > limits.max_inputs or any(
                not isinstance(t, str) or not t.strip() for t in texts
            ):
                raise EmbeddingError("document embedding input count/content budget exceeded")
            sizes = [len(t.encode("utf-8")) for t in texts]
            if max(sizes) > limits.batch_bytes or sum(sizes) > limits.max_request_bytes:
                raise EmbeddingError("document embedding byte budget exceeded")
            # Exact text; never normalize whitespace, case, Unicode or task prefixes here.
            unique = list(dict.fromkeys(texts))
            count("unique_count", len(unique))
            count("deduplicated", len(texts) - len(unique))
        identity = None
        found: dict[CacheKey, list[float]] = {}
        keys = []
        generation = 0
        if self.cache is not None:
            with stage("identity"):
                identity = self._identity()
            keys = [
                CacheKey(
                    scope, identity.fingerprint(), hashlib.sha256(t.encode("utf-8")).hexdigest()
                )
                for t in unique
            ]
            with stage("cache_lookup"):
                generation, found = self.cache.lookup(keys)
        else:
            keys = [
                CacheKey(scope, "uncached", hashlib.sha256(t.encode("utf-8")).hexdigest())
                for t in unique
            ]
        missing = [i for i, key in enumerate(keys) if key not in found]
        count("cache_hits", len(found))
        count("cache_misses", len(missing))
        pending: dict[CacheKey, list[float]] = {}
        batches: list[list[int]] = []
        for index in missing:
            size = len(unique[index].encode("utf-8"))
            if (
                not batches
                or len(batches[-1]) >= limits.batch_size
                or sum(len(unique[i].encode("utf-8")) for i in batches[-1]) + size
                > limits.batch_bytes
            ):
                batches.append([])
            batches[-1].append(index)
        for batch in batches:
            with stage("provider"):
                count("provider_calls")
                count("provider_input_count", len(batch))
                try:
                    vectors = self.provider.embed_documents([unique[i] for i in batch])
                    validate_vectors(vectors, count=len(batch), dim=self.provider.dim)
                except Exception as exc:
                    raise EmbeddingError("document embedding provider failed") from exc
            pending.update(
                (keys[i], list(vector)) for i, vector in zip(batch, vectors, strict=True)
            )
        if self.cache is not None:
            with stage("identity"):
                if self._identity() != identity:
                    raise EmbeddingError("embedding identity changed during request")
            with stage("cache_store"):
                count("cache_writes", self.cache.put_many(pending, generation=generation))
        values = {**found, **pending}
        ordered = {text: values[key] for text, key in zip(unique, keys, strict=True)}
        return [list(ordered[t]) for t in texts]
