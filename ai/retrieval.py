"""Shared candidate search used by the live RAG path and fixture evaluations.

The current engine is dense-only. Database hydration and fixture labels remain
adapter-specific; future candidate fusion/reranking belongs behind this seam.
"""

from __future__ import annotations

from ai.embedder import Embedder
from vector.client import VectorMatch, VectorStore


def retrieve_candidates(
    query: str,
    *,
    embedder: Embedder,
    store: VectorStore,
    namespace: str,
    top_k: int,
    metadata_filter: dict[str, object] | None = None,
) -> list[VectorMatch]:
    if not namespace:
        raise ValueError("namespace is required for retrieval")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    vector = embedder.embed_query(query)
    return store.query(namespace, vector, top_k=top_k, metadata_filter=metadata_filter)
