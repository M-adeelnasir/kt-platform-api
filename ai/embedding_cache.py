"""Bounded process-local document-vector LRU. Keys hold identities, not source text.

Vectors retain float64 precision. No persistent/shared cache or query-answer cache.
An invalidation generation fences writes from any already-running cache request.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import uuid
from array import array
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from time import monotonic


@dataclass(frozen=True)
class EmbeddingScope:
    workspace_id: uuid.UUID
    knowledge_base_id: uuid.UUID
    source_id: uuid.UUID


@dataclass(frozen=True)
class EmbeddingIdentity:
    endpoint: str
    model: str
    artifact_digest: str
    dimensions: int
    document_prefix: str
    query_prefix: str
    adapter: str = "ollama-embed-exact-utf8-v1"
    task: str = "document"
    truncate: bool = False

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class CacheKey:
    scope: EmbeddingScope
    identity: str
    text_sha256: str


@dataclass(frozen=True)
class _Entry:
    values: array[float]
    inserted_at: float


class EmbeddingCache:
    def __init__(
        self,
        *,
        max_entries: int = 2048,
        max_bytes: int = 16 * 1024 * 1024,
        ttl_seconds: float = 900,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if (
            type(max_entries) is not int
            or not 1 <= max_entries <= 100000
            or type(max_bytes) is not int
            or not 1 <= max_bytes <= 1024 * 1024 * 1024
            or not math.isfinite(ttl_seconds)
            or not 0 < ttl_seconds <= 86400
        ):
            raise ValueError("invalid embedding cache limits")
        self.max_entries, self.max_bytes, self.ttl_seconds = max_entries, max_bytes, ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[CacheKey, _Entry] = OrderedDict()
        self._bytes = 0
        self._generation = 0
        self._lock = threading.RLock()

    def _remove(self, key: CacheKey) -> None:
        self._bytes -= len(self._entries.pop(key).values) * 8

    def _expire(self, now: float) -> None:
        for key in [
            k for k, entry in self._entries.items() if now - entry.inserted_at >= self.ttl_seconds
        ]:
            self._remove(key)

    def lookup(self, keys: list[CacheKey]) -> tuple[int, dict[CacheKey, list[float]]]:
        with self._lock:
            self._expire(self._clock())
            result = {}
            for key in keys:
                if (entry := self._entries.get(key)) is not None:
                    self._entries.move_to_end(key)
                    result[key] = entry.values.tolist()
            return self._generation, result

    def put_many(self, values: Mapping[CacheKey, list[float]], *, generation: int) -> int:
        # Provider validation happens first. Construct the bounded payload before mutation.
        packed = {key: array("d", vector) for key, vector in values.items()}
        with self._lock:
            if generation != self._generation:
                return 0
            now = self._clock()
            self._expire(now)
            inserted = 0
            for key, vector in packed.items():
                size = len(vector) * 8
                if size > self.max_bytes:
                    continue
                if key in self._entries:
                    self._remove(key)
                while self._entries and (
                    len(self._entries) >= self.max_entries or self._bytes + size > self.max_bytes
                ):
                    self._remove(next(iter(self._entries)))
                self._entries[key] = _Entry(vector, now)
                self._bytes += size
                inserted += 1
            return inserted

    def invalidate(
        self,
        workspace_id: uuid.UUID,
        *,
        knowledge_base_id: uuid.UUID | None = None,
        source_id: uuid.UUID | None = None,
    ) -> int:
        with self._lock:
            keys = [
                k
                for k in self._entries
                if k.scope.workspace_id == workspace_id
                and (knowledge_base_id is None or k.scope.knowledge_base_id == knowledge_base_id)
                and (source_id is None or k.scope.source_id == source_id)
            ]
            for key in keys:
                self._remove(key)
            # A global epoch stays bounded; any invalidation fences all in-flight writes.
            self._generation += 1
            return len(keys)

    @property
    def retained(self) -> tuple[int, int]:
        with self._lock:
            self._expire(self._clock())
            return len(self._entries), self._bytes
