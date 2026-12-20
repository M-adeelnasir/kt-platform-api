"""Shared candidate search used by the live RAG path and fixture evaluations.

Database hydration and fixture labels remain adapter-specific. Lexical statistics
are scope-filtered before scoring; fusion uses ranks rather than incomparable scores.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from ai.embedder import Embedder
from ai.lexical import BM25Index
from ai.telemetry import count, stage, traced
from vector.client import VectorMatch, VectorStore

RetrievalMode = Literal["dense", "lexical", "hybrid"]


class RetrievalCapacityError(RuntimeError):
    """The scoped corpus exceeds the configured application-side BM25 budget."""


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[VectorMatch]], *, top_k: int, rank_constant: int = 60
) -> list[VectorMatch]:
    if type(top_k) is not int or top_k < 1 or type(rank_constant) is not int or rank_constant < 1:
        raise ValueError("top_k and rank_constant must be positive integers")
    scores: dict[str, float] = defaultdict(float)
    originals: dict[str, VectorMatch] = {}
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    for branch, ranking in enumerate(rankings):
        seen: set[str] = set()
        for rank, match in enumerate(ranking, start=1):
            if match.id in seen:
                continue
            seen.add(match.id)
            originals.setdefault(match.id, match)
            ranks[match.id][f"rrf_branch_{branch}_rank"] = rank
            scores[match.id] += 1.0 / (rank_constant + rank)
    return [
        VectorMatch(
            rid, score, {**originals[rid].metadata, **ranks[rid], "retrieval_score_type": "rrf"}
        )
        for rid, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    ]


@traced("candidate_retrieval")
def retrieve_candidates(
    query: str,
    *,
    embedder: Embedder | None,
    store: VectorStore | None,
    namespace: str,
    top_k: int,
    metadata_filter: dict[str, object] | None = None,
    mode: RetrievalMode = "dense",
    lexical_index: BM25Index | None = None,
    candidate_k: int = 40,
    rank_constant: int = 60,
) -> list[VectorMatch]:
    if not namespace:
        raise ValueError("namespace is required for retrieval")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if mode not in ("dense", "lexical", "hybrid"):
        raise ValueError("unknown retrieval mode")
    if mode != "dense" and (lexical_index is None or lexical_index.namespace != namespace):
        raise ValueError("a matching scoped lexical index is required")
    if mode == "hybrid" and (type(candidate_k) is not int or candidate_k < top_k):
        raise ValueError("candidate_k must be an integer >= top_k")
    if type(rank_constant) is not int or rank_constant < 1:
        raise ValueError("rank_constant must be a positive integer")
    limit = candidate_k if mode == "hybrid" else top_k
    dense: list[VectorMatch] = []
    if mode != "lexical":
        if embedder is None or store is None:
            raise ValueError("dense retrieval requires an embedder and vector store")
        with stage("query_embedding"):
            vector = embedder.embed_query(query)
        with stage("dense_search"):
            dense = store.query(namespace, vector, top_k=limit, metadata_filter=metadata_filter)
    with stage("lexical_search"):
        lexical = (
            lexical_index.query(namespace, query, top_k=limit, metadata_filter=metadata_filter)
            if mode != "dense" and lexical_index is not None
            else []
        )
    count("dense_candidates", len(dense))
    count("lexical_candidates", len(lexical))
    if mode == "dense":
        return dense
    if mode == "lexical":
        return lexical
    with stage("rank_fusion"):
        return reciprocal_rank_fusion([dense, lexical], top_k=top_k, rank_constant=rank_constant)
