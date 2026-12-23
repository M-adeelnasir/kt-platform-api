"""Full-answer latency through a running API: retrieval, model generation, checks, and storage.

uv run python -m evals.answer_latency --kb-id KB-UUID --questions questions.txt --output report.json

Questions are asked one at a time, one per line in the file. Each is a real request, so it is saved
in the knowledge base's answer history. The report holds timings and outcomes, not text.
"""

from __future__ import annotations

import argparse
import json
import platform
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx

from evals.retrieval_load import summary


def ask(client: httpx.Client, kb_id: uuid.UUID, question: str) -> tuple[str, float]:
    """Outcome and elapsed milliseconds. Failures are never counted as answers."""
    started = perf_counter()
    try:
        response = client.post(f"/knowledge-bases/{kb_id}/ask", json={"question": question})
        if response.status_code == 200:
            outcome = "abstained" if response.json()["abstained"] else "answered"
        else:
            outcome = f"http_{response.status_code}"
    except httpx.TimeoutException:
        outcome = "timeout"
    except httpx.TransportError:
        outcome = "unreachable"
    return outcome, (perf_counter() - started) * 1000


def report(results: list[tuple[str, float]]) -> dict[str, object]:
    """The first request is separate because it can include model loading and the index build."""
    warm = results[1:]

    def timing(outcomes: set[str]) -> dict[str, float | int] | None:
        values = [ms for outcome, ms in warm if outcome in outcomes]
        return summary(values) if values else None

    return {
        "outcomes": dict(Counter(outcome for outcome, _ in results)),
        "first_request": {"outcome": results[0][0], "ms": round(results[0][1], 2)},
        "answered": timing({"answered"}),
        "answered_or_abstained": timing({"answered", "abstained"}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-id", type=uuid.UUID, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = args.questions.read_text(encoding="utf-8-sig").splitlines()
    questions = [q for line in lines if (q := line.strip())] * args.repeat
    if len(questions) < 2:
        raise SystemExit("provide at least two questions; the first request is reported separately")
    results = []
    with httpx.Client(base_url=args.api, timeout=args.timeout_seconds) as client:
        for number, question in enumerate(questions, 1):
            results.append(ask(client, args.kb_id, question))
            outcome, ms = results[-1]
            print(f"{number}/{len(questions)} {outcome} {ms / 1000:.1f}s", flush=True)
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": "sequential POST /ask, including retrieval, generation, and storage",
        "platform": platform.platform(),
        "requests": len(results),
        **report(results),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
