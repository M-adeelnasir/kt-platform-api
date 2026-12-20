"""Cache isolation, exact inputs, bounded work, partial failures and invalidation races."""

from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import pytest
from pydantic import ValidationError

from ai.document_embeddings import DocumentEmbeddingService, EmbeddingError, EmbeddingLimits
from ai.embedding_cache import EmbeddingCache, EmbeddingIdentity, EmbeddingScope
from ai.telemetry import collect_traces
from config.settings import Settings

SCOPE = EmbeddingScope(uuid.UUID(int=1), uuid.UUID(int=2), uuid.UUID(int=3))
IDENTITY = EmbeddingIdentity("http://local", "model:1", "a" * 64, 3, "doc: ", "query: ")


class Provider:
    dim = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.fail_at: int | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        if self.fail_at == len(self.calls):
            raise TimeoutError("PRIVATE provider error")
        return [[float(len(text)), 1.0, *([0.125] * (self.dim - 2))] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        raise AssertionError("document cache must not embed queries")


def service(provider: Provider, cache: EmbeddingCache) -> DocumentEmbeddingService:
    # Keep runtime construction explicit so cached data always has an artifact pin.
    return DocumentEmbeddingService(
        provider, cache=cache, identity=lambda: IDENTITY, expected_digest=IDENTITY.artifact_digest
    )


def test_order_deduplication_exact_text_and_returned_vector_independence() -> None:
    provider, cache = Provider(), EmbeddingCache()
    cached = service(provider, cache)
    texts = ["café", "cafe\u0301", " café", "café", "café\n"]
    cold = cached.embed_documents(texts, scope=SCOPE)
    assert provider.calls == [[texts[0], texts[1], texts[2], texts[4]]]
    cold[0][0] = 999
    assert cold[3][0] != 999
    warm = cached.embed_documents(texts, scope=SCOPE)
    assert warm[0][0] == 4 and warm[3][0] == 4
    assert len(provider.calls) == 1
    assert cache.retained == (4, 4 * 3 * 8)


@pytest.mark.parametrize("field", ["workspace_id", "knowledge_base_id", "source_id"])
def test_no_cross_scope_reuse(field: str) -> None:
    provider, cache = Provider(), EmbeddingCache()
    cached = service(provider, cache)
    cached.embed_documents(["same"], scope=SCOPE)
    cached.embed_documents(["same"], scope=replace(SCOPE, **{field: uuid.UUID(int=99)}))
    assert len(provider.calls) == 2


@pytest.mark.parametrize(
    "new",
    [
        replace(IDENTITY, endpoint="http://other"),
        replace(IDENTITY, model="other:1"),
        replace(IDENTITY, artifact_digest="b" * 64),
        replace(IDENTITY, document_prefix="other: "),
        replace(IDENTITY, query_prefix="other: "),
        replace(IDENTITY, adapter="adapter-v2"),
        replace(IDENTITY, dimensions=4),
    ],
    ids=["endpoint", "model", "digest", "doc-prefix", "query-prefix", "adapter", "dimensions"],
)
def test_all_embedding_configuration_dimensions_separate_entries(
    new: EmbeddingIdentity,
) -> None:
    provider, cache = Provider(), EmbeddingCache()
    service(provider, cache).embed_documents(["same"], scope=SCOPE)
    provider.dim = new.dimensions
    changed = DocumentEmbeddingService(
        provider, cache=cache, identity=lambda: new, expected_digest=new.artifact_digest
    )
    changed.embed_documents(["same"], scope=SCOPE)
    assert len(provider.calls) == 2


def test_batch_count_and_raw_utf8_bytes_are_both_bounded() -> None:
    provider = Provider()
    batcher = DocumentEmbeddingService(
        provider, limits=EmbeddingLimits(batch_size=2, batch_bytes=5)
    )
    result = batcher.embed_documents(["éé", "ab", "cd", "éé"], scope=SCOPE)
    assert provider.calls == [["éé"], ["ab", "cd"]]
    assert len(result) == 4 and result[0] == result[3]


@pytest.mark.parametrize("texts", [["too long"], ["a", "b", "c"], ["  "]])
def test_admission_fails_before_provider_or_cache_writes(texts: list[str]) -> None:
    provider, cache = Provider(), EmbeddingCache()
    cached = DocumentEmbeddingService(
        provider,
        cache=cache,
        identity=lambda: IDENTITY,
        expected_digest=IDENTITY.artifact_digest,
        limits=EmbeddingLimits(batch_bytes=5, max_inputs=2),
    )
    with pytest.raises(EmbeddingError, match="budget"):
        cached.embed_documents(texts, scope=SCOPE)
    assert provider.calls == [] and cache.retained == (0, 0)


def test_late_batch_failure_publishes_no_new_cache_values_and_logs_no_source() -> None:
    provider, cache = Provider(), EmbeddingCache()
    provider.fail_at = 2
    cached = DocumentEmbeddingService(
        provider,
        cache=cache,
        identity=lambda: IDENTITY,
        expected_digest=IDENTITY.artifact_digest,
        limits=EmbeddingLimits(batch_size=1),
    )
    with collect_traces() as traces, pytest.raises(EmbeddingError):
        cached.embed_documents(["PRIVATE source 1", "PRIVATE source 2"], scope=SCOPE)
    assert cache.retained == (0, 0)
    assert traces[0].status == "error" and traces[0].error_type == "EmbeddingError"
    assert traces[0].failed_stage == "provider"
    assert traces[0].counts["provider_calls"] == 2
    assert "PRIVATE" not in json.dumps(asdict(traces[0]))


def test_warm_hits_still_verify_identity_before_returning_vectors() -> None:
    provider, cache = Provider(), EmbeddingCache()
    cached = service(provider, cache)
    cached.embed_documents(["same"], scope=SCOPE)
    identities = iter([IDENTITY, replace(IDENTITY, artifact_digest="b" * 64)])
    cached.identity = lambda: next(identities)
    with pytest.raises(EmbeddingError, match="pin"):
        cached.embed_documents(["same"], scope=SCOPE)
    assert len(provider.calls) == 1


def test_lru_payload_limit_and_ttl_are_not_extended_by_hits() -> None:
    now = [0.0]
    provider = Provider()
    cache = EmbeddingCache(max_entries=2, max_bytes=48, ttl_seconds=10, clock=lambda: now[0])
    cached = service(provider, cache)
    cached.embed_documents(["a", "b"], scope=SCOPE)
    cached.embed_documents(["a"], scope=SCOPE)
    cached.embed_documents(["c"], scope=SCOPE)
    assert cache.retained == (2, 48)
    cached.embed_documents(["b"], scope=SCOPE)
    assert len(provider.calls) == 3
    now[0] = 9
    cached.embed_documents(["b"], scope=SCOPE)
    assert len(provider.calls) == 3
    now[0] = 10
    cached.embed_documents(["b"], scope=SCOPE)
    assert len(provider.calls) == 4
    tiny = EmbeddingCache(max_bytes=8)
    assert service(provider, tiny).embed_documents(["a"], scope=SCOPE)
    assert tiny.retained == (0, 0)


def test_invalidation_fences_inflight_writes_without_holding_lock_during_inference() -> None:
    started, release = threading.Event(), threading.Event()

    class BlockingProvider(Provider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            started.set()
            assert release.wait(2)
            return super().embed_documents(texts)

    provider, cache = BlockingProvider(), EmbeddingCache()
    cached = service(provider, cache)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(cached.embed_documents, ["a"], scope=SCOPE)
        try:
            assert started.wait(2)
            assert cache.invalidate(SCOPE.workspace_id, source_id=SCOPE.source_id) == 0
        finally:
            release.set()
        assert future.result(timeout=2)
    assert cache.retained == (0, 0)
    cached.embed_documents(["a"], scope=SCOPE)
    other_scope = replace(SCOPE, source_id=uuid.UUID(int=44))
    cached.embed_documents(["b"], scope=other_scope)
    assert cache.invalidate(SCOPE.workspace_id, source_id=SCOPE.source_id) == 1
    assert cache.retained[0] == 1


def test_cache_requires_artifact_pin_and_empty_batch_avoids_provider() -> None:
    provider = Provider()
    with pytest.raises(EmbeddingError, match="pin"):
        DocumentEmbeddingService(provider, cache=EmbeddingCache())
    with pytest.raises(ValidationError, match="digest"):
        Settings(embed_cache_enabled=True)
    assert DocumentEmbeddingService(provider).embed_documents([], scope=SCOPE) == []
    assert not provider.calls
