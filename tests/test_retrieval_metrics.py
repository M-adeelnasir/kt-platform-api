"""Hand-calculated ranking examples and policies that prevent misleading scores."""

from __future__ import annotations

import math

import pytest

from evals.metrics import score_ranking


def test_graded_example_distinguishes_coverage_from_order() -> None:
    # Gains in actual order: 0, 1, 3. Ideal order: 3, 1, 0.
    scores = score_ranking(
        ["noise", "useful", "direct"], {"noise": 0, "useful": 1, "direct": 2}, k=3
    )
    assert scores.recall == 1.0
    assert scores.precision == pytest.approx(2 / 3)
    assert scores.reciprocal_rank == 0.5
    assert scores.ndcg == pytest.approx(0.5868826714)
    assert scores.relevant_total == 2
    assert scores.unjudged_at_k == 0


def test_ideal_ranking_scores_one_but_precision_uses_full_budget() -> None:
    scores = score_ranking(["direct", "useful"], {"direct": 2, "useful": 1}, k=3)
    assert scores.recall == scores.reciprocal_rank == scores.ndcg == 1.0
    assert scores.precision == pytest.approx(2 / 3)


def test_ideal_denominator_includes_missing_better_evidence() -> None:
    scores = score_ranking(["useful", "direct"], {"useful": 1, "direct": 2}, k=1)
    assert scores.recall == 0.5
    assert scores.precision == scores.reciprocal_rank == 1.0
    assert scores.ndcg == pytest.approx(1 / 3)


def test_duplicates_consume_slots_without_repeated_credit() -> None:
    scores = score_ranking(["a", "a", "b"], {"a": 2, "b": 1}, k=2)
    assert scores.returned_at_k == 2
    assert scores.recall == scores.precision == 0.5
    assert scores.ndcg == pytest.approx(3 / (3 + 1 / math.log2(3)))


def test_unjudged_is_not_silently_reported_as_judged_irrelevant() -> None:
    scores = score_ranking(["unknown", "irrelevant", "hit"], {"irrelevant": 0, "hit": 1}, k=3)
    assert scores.unjudged_at_k == 1
    assert scores.reciprocal_rank == pytest.approx(1 / 3)


@pytest.mark.parametrize("ranking", [[], ["miss"], ["miss", "hit"]])
def test_no_hit_inside_cutoff_has_zero_scores(ranking: list[str]) -> None:
    scores = score_ranking(ranking, {"hit": 1}, k=1)
    assert scores.recall == scores.precision == scores.reciprocal_rank == scores.ndcg == 0.0


@pytest.mark.parametrize("judgments", [{}, {"a": 0}])
def test_no_positive_judgments_are_unscored(judgments: dict[str, int]) -> None:
    scores = score_ranking(["a"], judgments, k=3)
    assert scores.relevant_total == 0
    assert scores.recall is scores.precision is scores.reciprocal_rank is scores.ndcg is None


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_cutoff_rejected(k: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        score_ranking([], {}, k=k)


@pytest.mark.parametrize("grade", [-1, 3, True, 1.5])
def test_invalid_grade_rejected(grade: int) -> None:
    with pytest.raises(ValueError, match="grades"):
        score_ranking(["a"], {"a": grade}, k=1)


def test_missing_results_do_not_shrink_precision_denominator() -> None:
    assert score_ranking(["a"], {"a": 1}, k=5).precision == 0.2
