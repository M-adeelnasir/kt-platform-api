"""Cache bounds, supersession, failure, and single construction under concurrency."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from ai.lexical import BM25Index, LexicalRecord, tokenize
from ai.lexical_cache import LexicalIndexCache, LexicalIndexKey


def index(size: int) -> BM25Index:
    return BM25Index("ns", [LexicalRecord(str(i), "text", {}) for i in range(size)])


def key(revision: int = 1) -> LexicalIndexKey:
    return LexicalIndexKey(uuid.uuid4(), uuid.uuid4(), revision, 1, False)


def test_least_recently_used_index_is_evicted_at_the_chunk_budget() -> None:
    cache = LexicalIndexCache(5)
    first, second, third = key(), key(), key()
    cache.get(first, lambda: index(2))
    cache.get(second, lambda: index(2))
    assert cache.get(first, lambda: index(2))[1] is True
    cache.get(third, lambda: index(2))
    assert cache.cached_chunks == 4
    assert cache.get(first, lambda: index(2))[1] is True
    assert cache.get(second, lambda: index(2))[1] is False


def test_new_revision_replaces_the_old_index() -> None:
    cache = LexicalIndexCache(10)
    old = key()
    cache.get(old, lambda: index(4))
    cache.get(replace(old, content_revision=2), lambda: index(3))
    assert cache.cached_chunks == 3


@pytest.mark.parametrize("budget", [0, 2])
def test_oversized_index_is_used_but_not_retained(budget: int) -> None:
    cache = LexicalIndexCache(budget)
    built, cached = cache.get(key(), lambda: index(3))
    assert len(built) == 3 and not cached and cache.cached_chunks == 0


def test_concurrent_requests_build_once() -> None:
    cache, shared = LexicalIndexCache(10), key()
    release, builds = threading.Event(), []

    def build() -> BM25Index:
        builds.append(1)
        assert release.wait(5)
        return index(1)

    with ThreadPoolExecutor(4) as pool:
        pending = [pool.submit(cache.get, shared, build) for _ in range(4)]
        release.set()
        results = [p.result(timeout=5) for p in pending]
    assert len(builds) == 1
    assert sorted(cached for _, cached in results) == [False, True, True, True]


def test_failed_build_is_not_cached() -> None:
    cache, shared = LexicalIndexCache(10), key()

    def fail() -> BM25Index:
        raise RuntimeError("database unavailable")

    with pytest.raises(RuntimeError):
        cache.get(shared, fail)
    assert cache.get(shared, lambda: index(1))[1] is False


def test_identifier_tokens_are_stable_across_repeated_calls() -> None:
    expected = ["parsehttpresponse", "parse", "http", "response", "max_chunks", "max", "chunks"]
    assert tokenize("parseHTTPResponse max_chunks") == expected
    assert tokenize("parseHTTPResponse max_chunks") == expected
