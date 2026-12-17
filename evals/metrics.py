"""Pure ranking metrics. Scores are fractions, never percentages.

Grades are 0 (irrelevant), 1 (useful), or 2 (directly relevant). Unjudged results
receive no gain but are counted separately. Duplicate results consume rank slots
and receive credit only once. Queries with no positive judgments are unscored.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RankingMetrics:
    k: int
    relevant_total: int
    returned_at_k: int
    unjudged_at_k: int
    recall: float | None
    precision: float | None
    reciprocal_rank: float | None
    ndcg: float | None


def score_ranking(
    ranked_ids: Sequence[str], relevance: Mapping[str, int], *, k: int
) -> RankingMetrics:
    """Score the first k slots; missing results count against Precision@k.

    Binary relevance for recall/precision/RR is grade > 0. nDCG uses exponential
    gain (2**grade - 1) and log2(rank + 1) discount. The ideal ranking includes
    ALL judged positives, including evidence absent from the returned results.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if any(type(grade) is not int or grade not in (0, 1, 2) for grade in relevance.values()):
        raise ValueError("relevance grades must be integers 0, 1, or 2")

    results = ranked_ids[:k]
    positive_grades = sorted((g for g in relevance.values() if g > 0), reverse=True)
    unjudged = sum(item not in relevance for item in results)
    if not positive_grades:
        return RankingMetrics(k, 0, len(results), unjudged, None, None, None, None)

    hits = 0
    reciprocal_rank = 0.0
    dcg = 0.0
    seen: set[str] = set()
    for rank, item in enumerate(results, start=1):
        if item in seen:
            continue
        seen.add(item)
        grade = relevance.get(item, 0)
        if grade > 0:
            hits += 1
            if not reciprocal_rank:
                reciprocal_rank = 1.0 / rank
            dcg += (2**grade - 1) / math.log2(rank + 1)

    ideal_dcg = sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(positive_grades[:k], start=1)
    )
    return RankingMetrics(
        k=k,
        relevant_total=len(positive_grades),
        returned_at_k=len(results),
        unjudged_at_k=unjudged,
        recall=hits / len(positive_grades),
        precision=hits / k,
        reciprocal_rank=reciprocal_rank,
        ndcg=dcg / ideal_dcg,
    )
