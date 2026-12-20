"""Development-only comparison of legacy windows, raw line packing, and AST children.

Span-union coverage is primary; file MRR/nDCG are separate coarse diagnostics.
uv run python -m evals.code_chunking --output code-chunking.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from ai.code_chunking import chunk_lines, chunk_python
from ai.context import EvidenceChunk, plan_context
from ai.embedder import Embedder
from ai.lexical import BM25Index, LexicalRecord
from ai.retrieval import retrieve_candidates
from config import get_settings
from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import (
    DeveloperDataset,
    DeveloperQuestion,
    Passage,
    build_passages,
    sha256,
)
from evals.embedding_models import PROFILES
from evals.metrics import score_ranking
from evals.retrieval import _digest, _git_output
from evals.snapshot_smoke import implementation_hash
from vector.client import InMemoryVectorStore, VectorRecord


def span_coverage(
    question: DeveloperQuestion, ranked: list[Passage], dataset: DeveloperDataset
) -> float | None:
    positive = [j for j in question.judgments if j.grade > 0]
    if not positive:
        return None
    sources = {s.path: s.text for s in dataset.sources}
    covered = 0
    for judgment in positive:
        source = sources[judgment.path]
        lines = source.splitlines(keepends=True)
        lo = sum(len(line) for line in lines[: judgment.start_line - 1])
        hi = sum(len(line) for line in lines[: judgment.end_line])
        cursor = lo
        spans = sorted(
            (max(lo, p.start_char), min(hi, p.end_char))
            for p in ranked
            if p.path == judgment.path and p.start_char < hi and p.end_char > lo
        )
        complete = True
        for start, end in spans:
            if start > cursor and source[cursor:start].strip():
                complete = False
                break
            cursor = max(cursor, end)
        if complete and not source[cursor:hi].strip():
            covered += 1
    return covered / len(positive)


def representations(
    dataset: DeveloperDataset,
) -> dict[str, tuple[list[Passage], dict[str, EvidenceChunk]]]:
    baseline = build_passages(dataset)
    ordinals: dict[str, int] = defaultdict(int)
    evidence = {}
    for p in baseline:
        evidence[p.passage_id] = EvidenceChunk(
            p.passage_id, p.path, ordinals[p.path], p.text, p.path
        )
        ordinals[p.path] += 1
    result = {"legacy_words": (baseline, evidence)}
    for name, chunker in (("raw_lines", chunk_lines), ("python_ast", chunk_python)):
        passages, children = [], {}
        for source in dataset.sources:
            for piece in chunker(source.text):
                identifier = f"{source.path}@{source.sha256}:C{piece.start_char}-{piece.end_char}"
                passages.append(
                    Passage(
                        passage_id=identifier,
                        path=source.path,
                        start_line=piece.start_line,
                        end_line=piece.end_line,
                        start_char=piece.start_char,
                        end_char=piece.end_char,
                        text=piece.text,
                    )
                )
                children[identifier] = EvidenceChunk(
                    identifier,
                    source.path,
                    piece.ordinal,
                    piece.text,
                    source.path,
                    piece.parent_key,
                    piece.symbol,
                )
        parent_counts: dict[str, int] = defaultdict(int)
        for child in children.values():
            parent_counts[child.parent_id] += 1
        if name == "python_ast" and any(size > 64 for size in parent_counts.values()):
            raise ValueError("frozen AST parent exceeds the live default child budget")
        result[name] = (passages, children)
    return result


def _mean(rows: list[dict[str, object]], key: str) -> float | None:
    values = [float(value) for row in rows if isinstance(value := row[key], (float, int))]
    return statistics.fmean(values) if values else None


def run_code_eval(dataset: DeveloperDataset, embedder: Embedder) -> dict[str, object]:
    started = perf_counter()
    variants = representations(dataset)
    parse_ms = (perf_counter() - started) * 1000
    store = InMemoryVectorStore()
    vector_cache: dict[str, list[float]] = {}
    indexes = {}
    started = perf_counter()
    for name, (corpus, _) in variants.items():
        missing = list(dict.fromkeys(p.text for p in corpus if p.text not in vector_cache))
        for offset in range(0, len(missing), 32):
            batch = missing[offset : offset + 32]
            vectors = embedder.embed_documents(batch)
            vector_cache.update(zip(batch, vectors, strict=True))
        store.upsert(name, [VectorRecord(p.passage_id, vector_cache[p.text], {}) for p in corpus])
        indexes[name] = BM25Index(name, [LexicalRecord(p.passage_id, p.text, {}) for p in corpus])
    index_ms = (perf_counter() - started) * 1000
    methods = {}
    for name, (corpus, evidence) in variants.items():
        by_id = {p.passage_id: p for p in corpus}
        rows: list[dict[str, object]] = []
        contexts: dict[str, list[dict[str, object]]] = {"anchors": [], "parent": []}
        for question in (q for q in dataset.questions if q.split == "dev"):
            started = perf_counter()
            hits = retrieve_candidates(
                question.question,
                embedder=embedder,
                store=store,
                namespace=name,
                top_k=40,
                candidate_k=40,
                mode="hybrid",
                lexical_index=indexes[name],
                rank_constant=60,
            )
            elapsed = (perf_counter() - started) * 1000
            ranked = [by_id[h.id] for h in hits[:5]]
            coverage = span_coverage(question, ranked, dataset)
            first = next(
                (
                    1.0 / k
                    for k in range(1, len(ranked) + 1)
                    if (span_coverage(question, ranked[:k], dataset) or 0) > 0
                ),
                0.0,
            )
            file_qrels: dict[str, int] = {}
            for judgment in question.judgments:
                file_qrels[judgment.path] = max(file_qrels.get(judgment.path, 0), judgment.grade)
            files = list(dict.fromkeys(p.path for p in ranked))
            file_scores = score_ranking(files, file_qrels, k=5)
            rows.append(
                {
                    "question_id": question.question_id,
                    "answerable": question.answerable,
                    "span_union_coverage_at_5": coverage,
                    "first_complete_span_rr_at_5": first if question.answerable else None,
                    "coarse_file_mrr_at_5": file_scores.reciprocal_rank,
                    "coarse_file_ndcg_at_5": file_scores.ndcg,
                    "retrieval_ms": elapsed,
                    "ranked_passages": [p.model_dump(exclude={"text"}) for p in ranked],
                }
            )
            anchors = [evidence[p.passage_id] for p in ranked]
            for expand in (False, True):
                plan = plan_context(
                    anchors, list(evidence.values()), expand=expand, max_bytes=16384, max_chunks=12
                )
                contexts["parent" if expand else "anchors"].append(
                    {
                        "question_id": question.question_id,
                        "span_union_coverage": span_coverage(
                            question, [by_id[c.id] for c in plan.chunks], dataset
                        ),
                        "bytes": plan.rendered_bytes,
                        "children": len(plan.chunks),
                        "parents_added": sum(r == "parent_context" for r in plan.roles.values()),
                        "selected_ids": [c.id for c in plan.chunks],
                        "parent_ids": plan.parent_ids,
                        "skipped": plan.skipped,
                    }
                )
        latencies = sorted(
            float(row["retrieval_ms"]) for row in rows if isinstance(row["retrieval_ms"], float)
        )
        methods[name] = {
            "corpus_children": len(corpus),
            "mean_child_words": statistics.fmean(len(p.text.split()) for p in corpus),
            "summary": {
                "questions": len(rows),
                "scored_questions": sum(
                    q.answerable for q in dataset.questions if q.split == "dev"
                ),
                **{
                    key: _mean(rows, key)
                    for key in (
                        "span_union_coverage_at_5",
                        "first_complete_span_rr_at_5",
                        "coarse_file_mrr_at_5",
                        "coarse_file_ndcg_at_5",
                    )
                },
                "retrieval_p50_ms": statistics.median(latencies),
                "retrieval_p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1],
            },
            "results": rows,
            "contexts": {
                variant: {
                    "summary": {
                        "span_union_coverage": _mean(values, "span_union_coverage"),
                        "mean_bytes": _mean(values, "bytes"),
                        "mean_children": _mean(values, "children"),
                        "mean_parents_added": _mean(values, "parents_added"),
                    },
                    "results": values,
                }
                for variant, values in contexts.items()
            },
        }
    return {
        "methods": methods,
        "parse_and_representation_ms": parse_ms,
        "embedding_and_index_ms": index_ms,
        "unique_embedding_texts": len(vector_cache),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        raw = args.dataset.read_text(encoding="utf-8")
        dataset = DeveloperDataset.model_validate_json(raw)
        profile, base_url = PROFILES["nomic"], get_settings().ollama_base_url
        digest, code = _digest(base_url, profile.model), implementation_hash(root)
        report = run_code_eval(dataset, profile.build(base_url))
        if (
            digest != _digest(base_url, profile.model)
            or code != implementation_hash(root)
            or raw != args.dataset.read_text(encoding="utf-8")
        ):
            raise ValueError("embedding, code, or frozen dataset changed")
        payload = {
            "schema_version": 1,
            "generated_at": datetime.now(UTC).isoformat(),
            "split": "dev",
            "dataset_sha256": sha256(raw),
            "snapshot_sha256": dataset.snapshot_sha256,
            "review_status": dataset.review_status,
            "embedding_model": profile.model,
            "embedding_digest": digest,
            "embedding_dimensions": profile.dimensions,
            "document_prefix": profile.document_prefix,
            "query_prefix": profile.query_prefix,
            "top_k": 5,
            "hybrid_branch_k": 40,
            "rrf_constant": 60,
            "context_max_bytes": 16384,
            "context_max_children": 12,
            "max_parent_children": 64,
            "embedding_cache_scope": "exact text deduplication within this experiment only",
            "coarse_file_metric_scope": "distinct files in five child hits; not passage nDCG",
            "span_metric_scope": "complete labeled span through selected source-interval union",
            "generation_and_live_db_latency_measured": False,
            "implementation_sha256": code,
            "starting_revision": _git_output(root, "rev-parse", "HEAD"),
            **report,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"Code chunking evaluation failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
