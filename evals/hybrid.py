"""One-index ablation of dense, BM25, and RRF on development questions only.

uv run python -m evals.hybrid --output hybrid-report.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx
from ollama import ResponseError

from ai.embedder import Embedder
from ai.lexical import BM25Index, LexicalRecord
from ai.retrieval import RetrievalMode, retrieve_candidates
from config import get_settings
from evals.developer import DEFAULT_DATASET, DeveloperResult, score_question, summarize
from evals.developer_dataset import DeveloperDataset, build_passages, sha256
from evals.embedding_models import PROFILES, model_resources
from evals.retrieval import _digest, _git_output, _implementation_hash
from vector.client import InMemoryVectorStore, VectorMatch, VectorRecord


@dataclass(frozen=True)
class AblationResult:
    methods: dict[RetrievalMode, list[DeveloperResult]]
    hits: dict[RetrievalMode, list[list[VectorMatch]]]
    passages: int
    dense_index_ms: float
    lexical_index_ms: float


def run_ablations(
    dataset: DeveloperDataset,
    embedder: Embedder,
    *,
    top_k: int = 5,
    candidate_k: int = 40,
    rank_constant: int = 60,
) -> AblationResult:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(candidate_k) is not int or candidate_k < top_k:
        raise ValueError("candidate_k must be an integer >= top_k")
    if type(rank_constant) is not int or rank_constant < 1:
        raise ValueError("rank_constant must be a positive integer")
    questions = [q for q in dataset.questions if q.split == "dev"]
    if not questions:
        raise ValueError("development split is empty")
    passages = build_passages(dataset)
    by_id = {p.passage_id: p for p in passages}
    namespace = f"hybrid_eval_{dataset.snapshot_sha256}"
    store = InMemoryVectorStore()
    started = perf_counter()
    for offset in range(0, len(passages), 32):
        batch = passages[offset : offset + 32]
        vectors = embedder.embed_documents([p.text for p in batch])
        store.upsert(
            namespace,
            [
                VectorRecord(p.passage_id, v, {"path": p.path})
                for p, v in zip(batch, vectors, strict=True)
            ],
        )
    dense_index_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    lexical = BM25Index(
        namespace, [LexicalRecord(p.passage_id, p.text, {"path": p.path}) for p in passages]
    )
    lexical_index_ms = (perf_counter() - started) * 1000
    methods: dict[RetrievalMode, list[DeveloperResult]] = {}
    hits: dict[RetrievalMode, list[list[VectorMatch]]] = {}
    for mode in ("dense", "lexical", "hybrid"):
        methods[mode], hits[mode] = [], []
        for question in questions:
            started = perf_counter()
            matches = retrieve_candidates(
                question.question,
                embedder=embedder,
                store=store,
                namespace=namespace,
                top_k=top_k,
                mode=mode,
                lexical_index=lexical,
                candidate_k=candidate_k,
                rank_constant=rank_constant,
            )
            ranked = [by_id[m.id] for m in matches]
            elapsed_ms = (perf_counter() - started) * 1000
            methods[mode].append(
                score_question(
                    question, ranked, passages, dataset, top_k=top_k, retrieval_ms=elapsed_ms
                )
            )
            hits[mode].append(matches)
    return AblationResult(methods, hits, len(passages), dense_index_ms, lexical_index_ms)


def quality_changes(
    baseline: list[DeveloperResult], candidate: list[DeveloperResult]
) -> dict[str, object]:
    changes = []
    deltas: list[float] = []
    for left, right in zip(baseline, candidate, strict=True):
        if left.question_id != right.question_id:
            raise ValueError("paired question IDs differ")
        if left.metrics.ndcg is not None and right.metrics.ndcg is not None:
            delta = right.metrics.ndcg - left.metrics.ndcg
            deltas.append(delta)
            changes.append(
                {
                    "question_id": left.question_id,
                    "ndcg_delta": delta,
                }
            )
    return {
        "scored_pairs": len(deltas),
        "mean_ndcg_delta": statistics.fmean(deltas) if deltas else None,
        "wins": sum(d > 0 and not math.isclose(d, 0, abs_tol=1e-12) for d in deltas),
        "losses": sum(d < 0 and not math.isclose(d, 0, abs_tol=1e-12) for d in deltas),
        "ties": sum(math.isclose(d, 0, abs_tol=1e-12) for d in deltas),
        "per_question": changes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=40)
    parser.add_argument("--rrf-constant", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        raw = args.dataset.read_text(encoding="utf-8")
        dataset = DeveloperDataset.model_validate_json(raw)
        if args.top_k < 1 or args.candidate_k < args.top_k or args.rrf_constant < 1:
            raise ValueError("invalid retrieval cutoffs or RRF constant")
        settings = get_settings()
        profile = PROFILES["nomic"]
        digest = _digest(settings.ollama_base_url, profile.model)
        implementation = _implementation_hash(root)
        result = run_ablations(
            dataset,
            profile.build(settings.ollama_base_url),
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            rank_constant=args.rrf_constant,
        )
        if _digest(settings.ollama_base_url, profile.model) != digest:
            raise ValueError("embedding model changed during benchmark")
        if implementation != _implementation_hash(root) or raw != args.dataset.read_text(
            encoding="utf-8"
        ):
            raise ValueError("implementation or dataset changed during benchmark")
        payload = {
            "schema_version": 1,
            "generated_at": datetime.now(UTC).isoformat(),
            "dataset_sha256": sha256(raw),
            "snapshot_sha256": dataset.snapshot_sha256,
            "dataset_id": dataset.dataset_id,
            "split": "dev",
            "review_status": dataset.review_status,
            "top_k": args.top_k,
            "candidate_k_per_hybrid_branch": args.candidate_k,
            "rrf_constant": args.rrf_constant,
            "bm25": {"k1": 1.2, "b": 0.75},
            "tokenizer": "unicode_words_full_identifiers_plus_snake_camel_parts_v1",
            "embed_model": profile.model,
            "embed_model_digest": digest,
            "embed_dim": profile.dimensions,
            "document_prefix": profile.document_prefix,
            "query_prefix": profile.query_prefix,
            "embedding_truncate": False,
            "passages": result.passages,
            "dense_index_ms": result.dense_index_ms,
            "lexical_index_ms": result.lexical_index_ms,
            "model_resources": model_resources(settings.ollama_base_url, profile.model),
            "latency_scope": "query embedding when used + candidate search/fusion + passage lookup",
            "live_db_fetch_and_per_request_lexical_build_measured": False,
            "implementation_sha256": implementation,
            "git_revision": _git_output(root, "rev-parse", "HEAD"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "methods": {
                mode: {
                    "summary": summarize(rows),
                    "results": [
                        {
                            **asdict(r),
                            "ranked_passages": [
                                p.model_dump(exclude={"text"}) for p in r.ranked_passages
                            ],
                            "hits": [asdict(m) for m in matches],
                        }
                        for r, matches in zip(rows, result.hits[mode], strict=True)
                    ],
                }
                for mode, rows in result.methods.items()
            },
            "paired_vs_dense": {
                mode: quality_changes(result.methods["dense"], rows)
                for mode, rows in result.methods.items()
                if mode != "dense"
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, ConnectionError, httpx.HTTPError, ResponseError) as exc:
        print(f"Hybrid benchmark failed: {exc}", file=sys.stderr)
        return 2
    for mode, rows in result.methods.items():
        print(f"{mode}: {json.dumps(summarize(rows))}")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
