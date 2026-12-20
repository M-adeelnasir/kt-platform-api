"""Hand-calculated support/abstention metrics and calibration leakage guards."""

from __future__ import annotations

from collections import Counter

import pytest

from ai.nli import NliScores
from evals.claim_dataset import cases
from evals.claim_verification import metrics, select_policy


def test_precision_coverage_and_abstention_denominators() -> None:
    report = metrics(
        ["supported", "supported", "contradicted", "insufficient"],
        ["supported", "insufficient", "supported", "insufficient"],
    )
    assert report["support_precision"] == 0.5
    assert report["supported_claim_coverage"] == 0.5
    assert report["false_supports"] == 1
    assert report["abstention_precision"] == 0.5
    assert report["abstention_recall"] == 0.5
    assert report["accuracy"] == 0.5
    assert report["confusion_expected_rows"]["contradicted"]["supported"] == 1
    assert metrics(["supported"], ["insufficient"])["support_precision"] is None
    assert metrics(["insufficient"], ["insufficient"])["supported_claim_coverage"] is None
    with pytest.raises(ValueError):
        metrics([], [])
    with pytest.raises(ValueError):
        metrics(["supported"], [])


def test_frozen_case_splits_and_policy_never_consume_audit_labels() -> None:
    dataset = cases()
    assert Counter(c.split for c in dataset) == {"calibration": 24, "audit": 24}
    assert len({c.id for c in dataset}) == 48
    assert len({(c.premise, c.hypothesis) for c in dataset}) == 48
    audit = [c for c in dataset if c.split == "audit"]
    with pytest.raises(ValueError, match="calibration"):
        select_policy(audit, [None] * len(audit))


def test_policy_selection_rejects_all_abstain_and_overconfident_false_supports() -> None:
    calibration = [c for c in cases() if c.split == "calibration"]
    _, eligible = select_policy(calibration, [None] * len(calibration))
    assert not eligible
    _, eligible = select_policy(calibration, [NliScores(0.001, 0.998, 0.001)] * len(calibration))
    assert not eligible
    scores: list[NliScores | None] = [
        NliScores(0.01, 0.98, 0.01) if c.expected == "supported" else NliScores(0.01, 0.01, 0.98)
        for c in calibration
    ]
    selected, eligible = select_policy(calibration, scores)
    assert eligible and selected.entailment_threshold == 0.98
