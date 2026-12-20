"""Synthetic prose challenges v1. Human review and real KT claim labels remain pending.

Calibration selects thresholds; audit is reported only after policy selection. These
small author-written scenarios are not an independently reviewed held-out benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ai.types import VerificationStatus


@dataclass(frozen=True)
class ClaimCase:
    id: str
    split: Literal["calibration", "audit"]
    category: str
    premise: str
    hypothesis: str
    expected: VerificationStatus


def cases() -> list[ClaimCase]:
    rows: list[tuple[Literal["calibration", "audit"], str, str, str, VerificationStatus]] = [
        (
            "calibration",
            "negation",
            "The billing worker retries failed charges.",
            "Failed charges are retried by the billing worker.",
            "supported",
        ),
        (
            "calibration",
            "negation",
            "Guest accounts cannot delete projects.",
            "Guest accounts are not allowed to delete projects.",
            "supported",
        ),
        (
            "calibration",
            "negation",
            "The billing worker never retries failed charges.",
            "The billing worker retries failed charges.",
            "contradicted",
        ),
        (
            "calibration",
            "negation",
            "The worker retries failed charges.",
            "The worker retries failed refunds.",
            "insufficient",
        ),
        (
            "calibration",
            "number",
            "The retry limit is five attempts.",
            "The retry limit is five attempts.",
            "supported",
        ),
        (
            "calibration",
            "number",
            "The cache expires after sixty seconds.",
            "The cache lifetime is sixty seconds.",
            "supported",
        ),
        (
            "calibration",
            "number",
            "The retry limit is five attempts, not three.",
            "The retry limit is three attempts.",
            "contradicted",
        ),
        (
            "calibration",
            "number",
            "The retry limit is five attempts.",
            "The retry delay is five seconds.",
            "insufficient",
        ),
        (
            "calibration",
            "version",
            "In release 2, the default search mode is dense.",
            "Release 2 uses dense search by default.",
            "supported",
        ),
        (
            "calibration",
            "version",
            "The migration guide for release 4 requires Python 3.12.",
            "Release 4 requires Python 3.12 according to its migration guide.",
            "supported",
        ),
        (
            "calibration",
            "version",
            "Release 2 uses dense search, not hybrid, by default.",
            "Release 2 uses hybrid search by default.",
            "contradicted",
        ),
        (
            "calibration",
            "version",
            "Release 2 uses dense search by default.",
            "Release 3 uses dense search by default.",
            "insufficient",
        ),
        (
            "calibration",
            "ownership",
            "Mina owns the deployment runbook.",
            "The deployment runbook is owned by Mina.",
            "supported",
        ),
        (
            "calibration",
            "ownership",
            "Sam wrote the billing runbook.",
            "Sam is the author of the billing runbook.",
            "supported",
        ),
        (
            "calibration",
            "ownership",
            "Mina, not Omar, owns the deployment runbook.",
            "Omar owns the deployment runbook.",
            "contradicted",
        ),
        (
            "calibration",
            "ownership",
            "Omar can read the deployment runbook.",
            "Omar wrote the deployment runbook.",
            "insufficient",
        ),
        (
            "calibration",
            "condition",
            "If the queue is full, the service rejects new jobs.",
            "When the queue is full, new jobs are rejected.",
            "supported",
        ),
        (
            "calibration",
            "condition",
            "Only administrators may export the audit log.",
            "Exporting the audit log requires administrator permission.",
            "supported",
        ),
        (
            "calibration",
            "condition",
            "When storage is full, uploads are rejected.",
            "When storage is full, uploads are accepted.",
            "contradicted",
        ),
        (
            "calibration",
            "condition",
            "If the queue is full, the service rejects new jobs.",
            "The queue is currently full.",
            "insufficient",
        ),
        (
            "calibration",
            "time",
            "As of Monday, the staging rollout is paused.",
            "The staging rollout was paused as of Monday.",
            "supported",
        ),
        (
            "calibration",
            "time",
            "The runbook schedules maintenance every Sunday.",
            "According to the runbook, maintenance happens every Sunday.",
            "supported",
        ),
        (
            "calibration",
            "time",
            "On Monday, the rollout was paused and not running.",
            "On Monday, the rollout was running.",
            "contradicted",
        ),
        (
            "calibration",
            "time",
            "The rollout was paused on Monday.",
            "The rollout is still paused on Friday.",
            "insufficient",
        ),
        (
            "audit",
            "negation",
            "The archive service does not remove original files.",
            "Original files are not removed by the archive service.",
            "supported",
        ),
        (
            "audit",
            "negation",
            "The archive service does not remove original files.",
            "The archive service removes original files.",
            "contradicted",
        ),
        (
            "audit",
            "negation",
            "The archive service removes temporary files.",
            "The archive service removes original files.",
            "insufficient",
        ),
        (
            "audit",
            "negation",
            "The archive service does not remove original files.",
            "The archive service encrypts original files.",
            "insufficient",
        ),
        (
            "audit",
            "number",
            "The upload limit is exactly twenty megabytes.",
            "Uploads have a limit of twenty megabytes.",
            "supported",
        ),
        (
            "audit",
            "number",
            "The upload limit is exactly twenty megabytes.",
            "The upload limit is exactly fifty megabytes.",
            "contradicted",
        ),
        (
            "audit",
            "number",
            "The upload limit is twenty megabytes.",
            "The download limit is twenty megabytes.",
            "insufficient",
        ),
        (
            "audit",
            "number",
            "The runbook says to retry failed uploads.",
            "Failed uploads are retried seven times.",
            "insufficient",
        ),
        (
            "audit",
            "version",
            "Version 8 requires an explicit region setting.",
            "An explicit region setting is required by version 8.",
            "supported",
        ),
        (
            "audit",
            "version",
            "Version 8 requires an explicit region setting.",
            "Version 8 does not require an explicit region setting.",
            "contradicted",
        ),
        (
            "audit",
            "version",
            "Version 7 supports CSV export.",
            "Version 8 supports CSV export.",
            "insufficient",
        ),
        (
            "audit",
            "version",
            "Version 8 supports CSV export.",
            "CSV export first appeared in version 8.",
            "insufficient",
        ),
        (
            "audit",
            "ownership",
            "Priya maintains the incident handbook.",
            "The incident handbook is maintained by Priya.",
            "supported",
        ),
        (
            "audit",
            "ownership",
            "Only Lina owns the payments service; Evan does not own it.",
            "Evan owns the payments service.",
            "contradicted",
        ),
        (
            "audit",
            "ownership",
            "Evan has access to the payments repository.",
            "Evan owns the payments service.",
            "insufficient",
        ),
        (
            "audit",
            "ownership",
            "Priya reviewed the incident handbook.",
            "Priya authored the incident handbook.",
            "insufficient",
        ),
        (
            "audit",
            "condition",
            "Exports are blocked whenever the audit service is offline.",
            "If the audit service is offline, exports are blocked.",
            "supported",
        ),
        (
            "audit",
            "condition",
            "If approval is missing, deployment is blocked.",
            "If approval is missing, deployment is allowed.",
            "contradicted",
        ),
        (
            "audit",
            "condition",
            "Exports are blocked when the audit service is offline.",
            "Exports are always blocked.",
            "insufficient",
        ),
        (
            "audit",
            "condition",
            "The operations team plans to disable public exports.",
            "Public exports are disabled.",
            "insufficient",
        ),
        (
            "audit",
            "time",
            "The incident report says service recovered at 14:00 UTC.",
            "According to the incident report, recovery occurred at 14:00 UTC.",
            "supported",
        ),
        (
            "audit",
            "time",
            "Recovery happened at 14:00 UTC, not 16:00 UTC.",
            "Recovery happened at 16:00 UTC.",
            "contradicted",
        ),
        (
            "audit",
            "time",
            "The service was healthy at 09:00 UTC.",
            "The service is healthy now.",
            "insufficient",
        ),
        (
            "audit",
            "time",
            "The service recovered at 14:00 UTC.",
            "The root cause was fixed at 14:00 UTC.",
            "insufficient",
        ),
    ]
    # Keep case order and identifiers fixed for report comparison.
    result = []
    for i, (split, category, premise, hypothesis, expected) in enumerate(rows, 1):
        assert split in {"calibration", "audit"}
        assert expected in {"supported", "contradicted", "insufficient"}
        result.append(
            ClaimCase(f"claim-v1-{i:03d}", split, category, premise, hypothesis, expected)
        )
    return result
