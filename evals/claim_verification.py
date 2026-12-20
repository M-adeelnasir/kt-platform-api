"""Reproducible, retrieval-independent NLI threshold calibration and challenge audit.

uv run --extra verification python -m evals.claim_verification --output report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from ai.nli import MODEL_ID, MODEL_REVISION, NliPair, NliScores, OnnxNli, VerificationError
from ai.types import VerificationStatus
from ai.verification import VerificationPolicy, decision
from evals.claim_dataset import ClaimCase, cases
from evals.retrieval import _git_output
from evals.snapshot_smoke import implementation_hash


class ClaimMetrics(TypedDict):
    count: int
    accepted: int
    false_supports: int
    support_precision: float | None
    supported_claim_coverage: float | None
    acceptance_rate: float
    accuracy: float
    abstention_precision: float | None
    abstention_recall: float | None
    confusion_expected_rows: dict[VerificationStatus, dict[VerificationStatus, int]]


def metrics(
    expected: list[VerificationStatus], predicted: list[VerificationStatus]
) -> ClaimMetrics:
    if not expected or len(expected) != len(predicted):
        raise ValueError("nonempty aligned decisions required")
    labels: list[VerificationStatus] = ["supported", "contradicted", "insufficient"]
    accepted = predicted.count("supported")
    true_supported = sum(a == b == "supported" for a, b in zip(expected, predicted, strict=True))
    # Abstention is the positive class: both contradiction and insufficient withhold the answer.
    abstained = sum(b != "supported" for b in predicted)
    expected_abstentions = sum(a != "supported" for a in expected)
    true_abstentions = sum(
        a != "supported" and b != "supported" for a, b in zip(expected, predicted, strict=True)
    )
    return {
        "count": len(expected),
        "accepted": accepted,
        "false_supports": accepted - true_supported,
        "support_precision": true_supported / accepted if accepted else None,
        "supported_claim_coverage": true_supported / expected.count("supported")
        if "supported" in expected
        else None,
        "acceptance_rate": accepted / len(expected),
        "accuracy": sum(a == b for a, b in zip(expected, predicted, strict=True)) / len(expected),
        "abstention_precision": true_abstentions / abstained if abstained else None,
        "abstention_recall": true_abstentions / expected_abstentions
        if expected_abstentions
        else None,
        "confusion_expected_rows": {
            a: {
                b: sum(x == a and y == b for x, y in zip(expected, predicted, strict=True))
                for b in labels
            }
            for a in labels
        },
    }


def select_policy(
    calibration: list[ClaimCase], scores: list[NliScores | None]
) -> tuple[VerificationPolicy, bool]:
    if (
        not calibration
        or any(c.split != "calibration" for c in calibration)
        or len(scores) != len(calibration)
    ):
        raise ValueError("policy selection accepts aligned calibration cases only")
    candidates = []
    for e in (0.8, 0.9, 0.95, 0.98, 0.995):
        for c in (0.8, 0.9, 0.95):
            policy = VerificationPolicy(e, c, 0.15)
            report = metrics(
                [v.expected for v in calibration], [decision(s, policy) for s in scores]
            )
            coverage = report["supported_claim_coverage"]
            if report["false_supports"] == 0 and report["accepted"] >= 4 and coverage is not None:
                candidates.append(
                    (
                        coverage,
                        report["accuracy"],
                        e,
                        c,
                        policy,
                    )
                )
    if not candidates:
        return VerificationPolicy(), False
    # Max coverage, then accuracy, then stricter thresholds; never inspect audit here.
    return max(candidates, key=lambda x: x[:4])[-1], True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path(".models/nli/deberta-v3-xsmall"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        measured = implementation_hash(root)
        dataset = cases()
        dataset_bytes = json.dumps([asdict(c) for c in dataset], sort_keys=True).encode()
        started = perf_counter()
        model = OnnxNli(args.model_path)
        load_ms = (perf_counter() - started) * 1000
        all_scores = []
        timings = []
        for case in dataset:
            started = perf_counter()
            all_scores.append(model.score([NliPair(case.premise, case.hypothesis)])[0])
            timings.append((perf_counter() - started) * 1000)
        calibration = [
            (c, s) for c, s in zip(dataset, all_scores, strict=True) if c.split == "calibration"
        ]
        selected, eligible = select_policy([c for c, _ in calibration], [s for _, s in calibration])
        policies = {
            "baseline_090": VerificationPolicy(0.9, 0.9, 0.15),
            "calibration_selected": selected,
        }
        rows = [
            {
                **asdict(case),
                "scores": asdict(score) if score else None,
                "latency_ms": elapsed,
                "predictions": {name: decision(score, policy) for name, policy in policies.items()},
            }
            for case, score, elapsed in zip(dataset, all_scores, timings, strict=True)
        ]
        summaries: dict[str, dict[str, ClaimMetrics]] = {}
        for name, policy in policies.items():
            summaries[name] = {}
            for split in ("calibration", "audit"):
                split_rows = [
                    (c, s) for c, s in zip(dataset, all_scores, strict=True) if c.split == split
                ]
                summaries[name][split] = metrics(
                    [c.expected for c, _ in split_rows],
                    [decision(s, policy) for _, s in split_rows],
                )
        if measured != implementation_hash(root):
            raise ValueError("implementation changed during measurement")
        report = {
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(),
            "implementation_sha256": measured,
            "git_revision": _git_output(root, "rev-parse", "HEAD"),
            "dataset": "synthetic-prose-claims-v1",
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "split_counts": dict(Counter(c.split for c in dataset)),
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "asset_hashes": model.asset_hashes,
            "python": sys.version,
            "platform": platform.platform(),
            "threads": 2,
            "model_load_ms": load_ms,
            "serial_pair_p50_ms": statistics.median(timings),
            "serial_pair_p95_ms": sorted(timings)[int(0.95 * (len(timings) - 1))],
            "policies": {name: asdict(p) for name, p in policies.items()},
            "calibration_gate_met": eligible,
            "selection_rule": (
                "calibration only; zero false supports; at least 4 accepted; "
                "maximize supported coverage, accuracy, stricter thresholds"
            ),
            "summaries": summaries,
            "rows": rows,
            "limits": [
                "synthetic author-written labels; independent review pending",
                "audit shares categories with calibration; not deployment validation",
                "softmax scores are not calibrated truth probabilities",
                "single cited prose pair; no retrieval or generated-answer quality measured",
                "code behavior requires separate checks; reserved developer retrieval split unused",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "calibration_gate_met": eligible,
                    "policies": report["policies"],
                    "summaries": summaries,
                    "serial_pair_p50_ms": report["serial_pair_p50_ms"],
                },
                indent=2,
            )
        )
        return 0
    except (VerificationError, OSError, ValueError) as exc:
        print(f"Claim evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
