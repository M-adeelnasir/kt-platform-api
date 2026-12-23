"""Process-local reuse of immutable BM25 indexes for one knowledge-base content revision.

Rebuilding the index for every question dominates lexical latency. Every write path that changes
chunks or document titles advances the knowledge base's content revision in the same transaction,
so a changed corpus produces a different key and entries never need explicit invalidation.
Callers read the revision before the chunks: a concurrent commit can only make an index newer
than its key, and hits are always rehydrated from current scoped rows.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from ai.lexical import BM25Index


@dataclass(frozen=True)
class LexicalIndexKey:
    workspace_id: uuid.UUID
    knowledge_base_id: uuid.UUID
    content_revision: int
    chunk_count: int
    search_headers: bool


class LexicalIndexCache:
    """LRU bounded by total indexed chunks. A corpus larger than the budget is never retained."""

    def __init__(self, max_chunks: int) -> None:
        if type(max_chunks) is not int or max_chunks < 0:
            raise ValueError("lexical cache budget must be a non-negative integer")
        self.max_chunks = max_chunks
        self._entries: OrderedDict[LexicalIndexKey, BM25Index] = OrderedDict()
        self._chunks = 0
        self._lock = threading.Lock()
        self._building: dict[LexicalIndexKey, threading.Lock] = {}

    def get(self, key: LexicalIndexKey, build: Callable[[], BM25Index]) -> tuple[BM25Index, bool]:
        """Return (index, was_cached). Concurrent requests for one corpus build it once."""
        with self._lock:
            if (found := self._lookup(key)) is not None:
                return found, True
            gate = self._building.setdefault(key, threading.Lock())
        with gate:
            with self._lock:
                if (found := self._lookup(key)) is not None:
                    return found, True
            try:
                index = build()
                self._store(key, index)
            finally:
                with self._lock:
                    self._building.pop(key, None)
        return index, False

    def _lookup(self, key: LexicalIndexKey) -> BM25Index | None:
        index = self._entries.get(key)
        if index is not None:
            self._entries.move_to_end(key)
        return index

    def _store(self, key: LexicalIndexKey, index: BM25Index) -> None:
        if len(index) > self.max_chunks:
            return
        with self._lock:
            # Older revisions of the same corpus can no longer be requested; drop them first.
            for old in [
                k
                for k in self._entries
                if (k.workspace_id, k.knowledge_base_id, k.search_headers)
                == (key.workspace_id, key.knowledge_base_id, key.search_headers)
            ]:
                self._chunks -= len(self._entries.pop(old))
            self._entries[key] = index
            self._chunks += len(index)
            while self._chunks > self.max_chunks:
                _, evicted = self._entries.popitem(last=False)
                self._chunks -= len(evicted)

    @property
    def cached_chunks(self) -> int:
        with self._lock:
            return self._chunks
