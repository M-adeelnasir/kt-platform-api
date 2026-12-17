"""Passage-level repository benchmark. Defaults to development questions only.

uv run python -m evals.developer --validate-only
uv run python -m evals.developer --top-k 5 --output developer-report.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from ollama import ResponseError

from ai.embedder import Embedder
from ai.providers import get_embedder
from ai.retrieval import retrieve_candidates
from config import get_settings
from evals.developer_dataset import (
    DeveloperDataset,
    DeveloperQuestion,
    Passage,
    build_passages,
    covers,
    passage_judgments,
    sha256,
)
from evals.embedding_models import PROFILES, model_resources
from evals.metrics import RankingMetrics, score_ranking
from evals.retrieval import _digest, _git_output, _implementation_hash
from vector.client import InMemoryVectorStore, VectorRecord

DEFAULT_DATASET = Path(__file__).parent / "datasets" / "kt_developer_v1.json"


@dataclass(frozen=True)
class DeveloperResult:
    question_id: str
    category: str
    question: str
    answerable: bool
    ranked_passages: list[Passage]
    metrics: RankingMetrics
    evidence_coverage: float | None
    retrieval_ms: float


def summarize(results: list[DeveloperResult]) -> dict[str, int | float | None]:
    def mean(values: list[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        return statistics.fmean(present) if present else None

    latencies = sorted(r.retrieval_ms for r in results)
    return {
        "questions": len(results),
        "scored_questions": sum(r.metrics.recall is not None for r in results),
        "unanswerable_excluded": sum(not r.answerable for r in results),
        "passage_recall_at_k": mean([r.metrics.recall for r in results]),
        "passage_precision_at_k": mean([r.metrics.precision for r in results]),
        "passage_mrr_at_k": mean([r.metrics.reciprocal_rank for r in results]),
        "passage_ndcg_at_k": mean([r.metrics.ndcg for r in results]),
        "evidence_coverage_at_k": mean([r.evidence_coverage for r in results]),
        "unjudged_result_slots": sum(r.metrics.unjudged_at_k for r in results),
        "retrieval_p50_ms": statistics.median(latencies) if latencies else None,
        "retrieval_p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
    }


def score_question(
    question: DeveloperQuestion,
    ranked: list[Passage],
    corpus: list[Passage],
    dataset: DeveloperDataset,
    *,
    top_k: int,
    retrieval_ms: float,
) -> DeveloperResult:
    sources = {s.path: s for s in dataset.sources}
    positive = [j for j in question.judgments if j.grade > 0]
    covered = sum(any(covers(p, j, sources[j.path]) for p in ranked[:top_k]) for j in positive)
    return DeveloperResult(
        question.question_id,
        question.category,
        question.question,
        question.answerable,
        ranked[:top_k],
        score_ranking(
            [p.passage_id for p in ranked],
            passage_judgments(question, corpus, dataset.sources),
            k=top_k,
        ),
        covered / len(positive) if positive else None,
        retrieval_ms,
    )


def run_developer_eval(
    dataset: DeveloperDataset,
    *,
    split: Literal["dev", "test"] = "dev",
    top_k: int = 5,
    embedder: Embedder | None = None,
) -> tuple[list[DeveloperResult], int, float]:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if split not in ("dev", "test"):
        raise ValueError("unknown split")
    questions = [q for q in dataset.questions if q.split == split]
    if not questions:
        raise ValueError(f"no questions in split {split}")
    passages = build_passages(dataset)
    by_id = {p.passage_id: p for p in passages}
    provider = get_embedder() if embedder is None else embedder
    store = InMemoryVectorStore()
    namespace = f"developer_eval_{dataset.snapshot_sha256}"
    started = perf_counter()
    # Bounded batches prevent a single large fixture corpus from exceeding model limits.
    for start in range(0, len(passages), 32):
        batch = passages[start : start + 32]
        vectors = provider.embed_documents([p.text for p in batch])
        store.upsert(
            namespace,
            [
                VectorRecord(p.passage_id, vector, {"path": p.path})
                for p, vector in zip(batch, vectors, strict=True)
            ],
        )
    index_ms = (perf_counter() - started) * 1000
    results = []
    for question in questions:
        started = perf_counter()
        matches = retrieve_candidates(
            question.question, embedder=provider, store=store, namespace=namespace, top_k=top_k
        )
        ranked = [by_id[m.id] for m in matches]
        elapsed_ms = (perf_counter() - started) * 1000
        results.append(
            score_question(
                question, ranked, passages, dataset, top_k=top_k, retrieval_ms=elapsed_ms
            )
        )
    return results, len(passages), index_ms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--embedding-profile",
        choices=tuple(PROFILES),
        help="evaluation model; leaves production settings unchanged",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--validate-only", action="store_true", help="offline validation; no model calls"
    )
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        raw_dataset = args.dataset.read_text(encoding="utf-8")
        dataset = DeveloperDataset.model_validate_json(raw_dataset)
        if args.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if args.validate_only:
            print(
                f"Validated {dataset.dataset_id}: {len(dataset.sources)} files, "
                f"{len(build_passages(dataset))} passages, "
                f"splits={dict(Counter(q.split for q in dataset.questions))}; "
                f"{dataset.review_status}"
            )
            return 0
        settings = get_settings()
        profile = PROFILES[args.embedding_profile] if args.embedding_profile else None
        model = profile.model if profile else settings.embed_model
        dimension = profile.dimensions if profile else settings.embed_dim
        model_digest = _digest(settings.ollama_base_url, model)
        implementation = _implementation_hash(root)
        results, passage_count, index_ms = run_developer_eval(
            dataset,
            split=args.split,
            top_k=args.top_k,
            embedder=profile.build(settings.ollama_base_url) if profile else None,
        )
        if _digest(settings.ollama_base_url, model) != model_digest:
            raise ValueError("embedding model changed during benchmark")
        if _implementation_hash(root) != implementation:
            raise ValueError("implementation changed during benchmark")
        if args.dataset.read_text(encoding="utf-8") != raw_dataset:
            raise ValueError("dataset changed during benchmark")
        payload = {
            "schema_version": 1,
            "generated_at": datetime.now(UTC).isoformat(),
            "dataset_id": dataset.dataset_id,
            "dataset_sha256": sha256(raw_dataset),
            "snapshot_sha256": dataset.snapshot_sha256,
            "source_parent_revision": dataset.parent_git_revision,
            "source_working_tree_dirty": dataset.working_tree_dirty,
            "review_status": dataset.review_status,
            "split": args.split,
            "top_k": args.top_k,
            "corpus_files": len(dataset.sources),
            "corpus_passages": passage_count,
            "index_ms": index_ms,
            "embedding_profile": args.embedding_profile or "production_settings",
            "embed_model": model,
            "embed_model_digest": model_digest,
            "embed_dim": dimension,
            "query_prefix": profile.query_prefix if profile else "search_query: ",
            "document_prefix": profile.document_prefix if profile else "search_document: ",
            "embedding_truncate": False,
            "model_resources": model_resources(settings.ollama_base_url, model)
            if profile
            else None,
            "estimated_float32_vector_bytes": 4 * dimension * passage_count,
            "chunker": {
                "name": "word_window",
                "words": dataset.words_per_chunk,
                "overlap": dataset.overlap_words,
            },
            "retriever": "dense_cosine_exact_in_memory",
            "judgment_unit": "source_span_mapped_to_passage",
            "judgment_policy": "full span containment; max matching grade; other passages unjudged",
            "latency_scope": (
                "serial query embedding + exact search + passage lookup; no generation/scoring"
            ),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git_revision": _git_output(root, "rev-parse", "HEAD"),
            "implementation_sha256": implementation,
            "summary": summarize(results),
            "by_category": {
                category: summarize([r for r in results if r.category == category])
                for category in sorted({r.category for r in results})
            },
            "results": [
                {
                    **asdict(r),
                    "ranked_passages": [p.model_dump(mode="json") for p in r.ranked_passages],
                }
                for r in results
            ],
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, ConnectionError, httpx.HTTPError, ResponseError) as exc:
        print(f"Developer benchmark failed: {exc}", file=sys.stderr)
        return 2
    print(f"{dataset.dataset_id} split={args.split}, k={args.top_k}, {passage_count} passages")
    print(json.dumps(summarize(results), indent=2))
    if args.output:
        print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
