"""Two real local-model calls through the live grounded-generation/verification path.

No retrieval, production DB, or vector writes. This is a functional smoke, not an
answer quality benchmark. uv run python -m evals.claim_answer_smoke --output smoke.json
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from ai.llm import LLMProvider
from ai.nli import MODEL_ID, MODEL_REVISION
from ai.providers import get_llm
from ai.rag import ContextChunk, generate_grounded_answer
from ai.types import LLMMessage, LLMResult
from config import get_settings
from evals.retrieval import _digest, _git_output
from evals.snapshot_smoke import implementation_hash


class RecordingLLM:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider
        self.last: LLMResult | None = None

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> LLMResult:
        self.last = self.provider.generate(messages, json_mode=json_mode, temperature=temperature)
        return self.last


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    measured = implementation_hash(root)
    settings = get_settings().model_copy(update={"verification_enabled": True})
    digest = _digest(settings.ollama_base_url, settings.llm_model)
    recorder = RecordingLLM(get_llm())
    context = [
        ContextChunk(
            chunk_id="synthetic-handbook-1",
            document_id="synthetic-handbook",
            text="The operations handbook states that the billing retry limit is five attempts.",
            title="Synthetic operations handbook",
        )
    ]
    rows = []
    for question, expected_abstention in [
        ("According to the handbook, what is the billing retry limit?", False),
        ("What is the database backup retention period?", True),
    ]:
        print(f"Generating: {question}", flush=True)
        started = perf_counter()
        with (
            patch("ai.rag.get_settings", return_value=settings),
            patch("ai.rag.get_llm", return_value=recorder),
        ):
            answer = generate_grounded_answer(question, context)
        assert recorder.last is not None
        rows.append(
            {
                "question": question,
                "expected_abstention": expected_abstention,
                "elapsed_ms": (perf_counter() - started) * 1000,
                "raw_model_result": recorder.last.model_dump(),
                "answer": answer.model_dump(),
                "acceptance_check_passed": answer.abstained == expected_abstention
                and answer.verification is not None
                and (expected_abstention or answer.verification.status == "supported"),
            }
        )
    if measured != implementation_hash(root) or digest != _digest(
        settings.ollama_base_url, settings.llm_model
    ):
        raise ValueError("implementation or generation model changed during smoke")
    report = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "implementation_sha256": measured,
        "git_revision": _git_output(root, "rev-parse", "HEAD"),
        "generation_model": settings.llm_model,
        "generation_model_digest": digest,
        "temperature": 0.0,
        "num_ctx": settings.llm_num_ctx,
        "nli_model": MODEL_ID,
        "nli_revision": MODEL_REVISION,
        "policy": {
            "entailment_threshold": settings.verification_entailment_threshold,
            "contradiction_threshold": settings.verification_contradiction_threshold,
            "margin": settings.verification_margin,
        },
        "context": [c.__dict__ for c in context],
        "rows": rows,
        "limits": [
            "two synthetic cases only; not a generated-answer quality estimate",
            "no retrieval, DB, vector, PostgreSQL, or concurrent-load measurement",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "acceptance_checks_passed": all(r["acceptance_check_passed"] for r in rows),
                "rows": [
                    {
                        "question": r["question"],
                        "answer": r["answer"],
                        "elapsed_ms": r["elapsed_ms"],
                    }
                    for r in rows
                ],
            },
            indent=2,
        )
    )
    return 0 if all(r["acceptance_check_passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
