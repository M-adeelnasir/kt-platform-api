"""Paired ANN/quantization studies; frozen dev queries plus a seeded synthetic workload.

uv run --extra indexes python -m evals.index_study --prepare-bundle --output-dir REPORTS
Later runs use the committed vector bundle without model/database/network access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

import faiss
import numpy as np
from threadpoolctl import threadpool_info

from evals.developer import DEFAULT_DATASET, score_question, summarize
from evals.developer_dataset import DeveloperDataset, build_passages
from evals.retrieval import _git_output
from evals.snapshot_smoke import implementation_hash
from evals.vector_bundle import DEFAULT_BUNDLE, array_identity, load_bundle, prepare_bundle
from vector.client import InMemoryVectorStore, VectorRecord
from vector.index_experiments import (
    ExperimentalIndex,
    IndexConfig,
    Matrix,
    native_threads,
    unit_vectors,
)


def percentile95(values: list[float]) -> float:
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def neighbor_agreement(
    documents: Matrix,
    queries: Matrix,
    oracle_ids: list[list[int]],
    oracle_scores: list[list[float]],
    observed: list[list[int]],
) -> dict[str, float]:
    if not len(queries) == len(oracle_ids) == len(oracle_scores) == len(observed):
        raise ValueError("neighbor agreement query counts differ")
    strict, tied, regrets = [], [], []
    for query, expected, scores, actual in zip(
        queries, oracle_ids, oracle_scores, observed, strict=True
    ):
        if not expected or len(actual) != len(expected) or len(set(actual)) != len(actual):
            raise ValueError("neighbor agreement requires complete unique top-k results")
        if min(actual) < 0 or max(actual) >= len(documents):
            raise ValueError("neighbor ID outside the corpus")
        exact_scores = documents[actual] @ query
        strict.append(len(set(actual).intersection(expected)) / len(expected))
        tied.append(float(np.count_nonzero(exact_scores >= scores[-1] - 1e-6)) / len(expected))
        regrets.append(max(0.0, statistics.fmean(scores) - float(np.mean(exact_scores))))
    return {
        "strict_neighbor_recall_at_k": statistics.fmean(strict),
        "tie_tolerant_neighbor_recall_at_k": statistics.fmean(tied),
        "tie_score_tolerance": 1e-6,
        "mean_original_dot_score_regret": statistics.fmean(regrets),
    }


def benchmark_variant(
    documents: Matrix,
    queries: Matrix,
    config: IndexConfig,
    *,
    k: int,
    repeats: int,
    seed: int,
    oracle_ids: list[list[int]],
    oracle_scores: list[list[float]],
) -> dict[str, object]:
    if type(repeats) is not int or not 1 <= repeats <= 10 or not 1 <= k <= 10:
        raise ValueError("invalid experiment repetition count/cutoff")
    index = ExperimentalIndex(documents, config)
    index.search(queries[:1], k)  # One explicit query warmup, excluded from timing.
    rankings: dict[int, list[int]] = {}
    returned_scores: list[float] = []
    latencies = []
    per_query: dict[int, list[float]] = {i: [] for i in range(len(queries))}
    rng = random.Random(seed)
    for _ in range(repeats):
        order = list(range(len(queries)))
        rng.shuffle(order)
        for i in order:
            started = perf_counter()
            ids, scores = index.search(queries[i : i + 1], k)
            elapsed = (perf_counter() - started) * 1000
            latencies.append(elapsed)
            per_query[i].append(elapsed)
            rankings.setdefault(i, ids[0].tolist())
            returned_scores.extend(float(x) for x in scores[0])
    observed = [rankings[i] for i in range(len(queries))]
    return {
        "name": config.name,
        **index.resources(documents),
        **neighbor_agreement(documents, queries, oracle_ids, oracle_scores, observed),
        "requests": len(latencies),
        "unique_queries": len(queries),
        "warmup_requests": 1,
        "concurrency": 1,
        "failures": 0,
        "search_p50_ms": statistics.median(latencies),
        "search_p95_ms": percentile95(latencies),
        "latency_samples_ms": latencies,
        "per_query_p50_ms": [statistics.median(per_query[i]) for i in range(len(queries))],
        "ranked_ids": observed,
        "native_returned_score_min": min(returned_scores),
        "native_returned_score_max": max(returned_scores),
    }


def configurations(lesson: Literal["ann", "quantization"], k: int) -> list[IndexConfig]:
    if lesson == "ann":
        return [
            IndexConfig("flat"),
            *[
                IndexConfig("hnsw", m=m, ef_search=max(k, ef))
                for m in (8, 16)
                for ef in (8, 32, 128)
            ],
        ]
    return [
        IndexConfig("flat"),
        IndexConfig("fp16"),
        IndexConfig("sq8"),
        IndexConfig("hnsw_sq8", ef_search=32),
        IndexConfig("sq8", rerank_factor=4),
    ]


def application_interop(
    documents: Matrix, queries: Matrix, oracle: list[list[int]], k: int
) -> float:
    store = InMemoryVectorStore()
    namespace = "offline_index_study"
    store.upsert(
        namespace, [VectorRecord(str(i), row.tolist(), {}) for i, row in enumerate(documents)]
    )
    overlaps = []
    for query, expected in zip(queries, oracle, strict=True):
        ids = {int(m.id) for m in store.query(namespace, query.tolist(), top_k=k)}
        overlaps.append(len(ids.intersection(expected)) / k)
    return statistics.fmean(overlaps)


def run_studies(
    *,
    bundle_path: Path,
    dataset_path: Path,
    output_dir: Path,
    lesson: Literal["ann", "quantization", "both"] = "both",
    k: int = 5,
    synthetic_rows: int = 8192,
    synthetic_queries: int = 128,
) -> list[Path]:
    if not 1 <= k <= 10 or not 512 <= synthetic_rows <= 20000 or not 16 <= synthetic_queries <= 256:
        raise ValueError("invalid bounded study workload size")
    root = Path(__file__).resolve().parents[1]
    measured = implementation_hash(root)
    bundle_digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    dataset_digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    bundle = load_bundle(bundle_path, dataset_path)
    dataset = DeveloperDataset.model_validate_json(dataset_path.read_bytes())
    passages = build_passages(dataset)
    questions = [q for q in dataset.questions if q.split == "dev"]
    seed = 20261220
    rng = np.random.default_rng(seed)
    synthetic_documents = unit_vectors(rng.standard_normal((synthetic_rows, 128)))
    synthetic_query_vectors = unit_vectors(rng.standard_normal((synthetic_queries, 128)))
    workloads = [
        ("kt_development", bundle.documents, bundle.queries, 5),
        ("synthetic_independent_gaussian", synthetic_documents, synthetic_query_vectors, 3),
    ]
    payloads: list[tuple[str, dict[str, object]]] = []
    selected_lessons: list[Literal["ann", "quantization"]] = (
        ["ann", "quantization"] if lesson == "both" else [lesson]
    )
    with native_threads(1):
        native_pools = [
            {key: value for key, value in pool.items() if key != "filepath"}
            for pool in threadpool_info()
        ]
        for selected in selected_lessons:
            sections = []
            for name, documents, queries, repeats in workloads:
                if k > len(documents):
                    raise ValueError("cutoff exceeds the corpus size")
                oracle = ExperimentalIndex(documents, IndexConfig("flat"))
                ids, scores = oracle.search(queries, k)
                oracle_ids, oracle_scores = ids.tolist(), scores.tolist()
                variants = configurations(selected, k)
                random.Random(seed).shuffle(variants)
                rows = []
                for config in variants:
                    print(f"{selected}: {name}: {config.name}", flush=True)
                    row = benchmark_variant(
                        documents,
                        queries,
                        config,
                        k=k,
                        repeats=repeats,
                        seed=seed,
                        oracle_ids=oracle_ids,
                        oracle_scores=oracle_scores,
                    )
                    if name == "kt_development":
                        rankings = row["ranked_ids"]
                        assert isinstance(rankings, list)
                        results = [
                            score_question(
                                q,
                                [passages[i] for i in ranking],
                                passages,
                                dataset,
                                top_k=k,
                                retrieval_ms=0,
                            )
                            for q, ranking in zip(questions, rankings, strict=True)
                        ]
                        row["development_quality"] = {
                            key: value
                            for key, value in summarize(results).items()
                            if not key.startswith("retrieval_")
                        }
                    rows.append(row)
                sections.append(
                    {
                        "name": name,
                        "documents": len(documents),
                        "dimensions": documents.shape[1],
                        "unique_queries": len(queries),
                        "query_repeats": repeats,
                        "input_vectors_sha256": array_identity(documents, queries),
                        "fp32_document_matrix_bytes": int(documents.nbytes),
                        "application_cosine_top_k_overlap": application_interop(
                            documents, queries, oracle_ids, k
                        )
                        if name == "kt_development"
                        else None,
                        "variant_execution_order": [c.name for c in variants],
                        "variants": rows,
                    }
                )
            payloads.append(
                (
                    selected,
                    {
                        "schema_version": 1,
                        "lesson": selected,
                        "generated_at": datetime.now(UTC).isoformat(),
                        "top_k": k,
                        "seed": seed,
                        "native_threads": 1,
                        "controlled_native_pools": native_pools,
                        "concurrency": 1,
                        "timing_scope": (
                            "serial wrapper validation + native search + optional exact candidate "
                            "reranking; no embedding/DB/network"
                        ),
                        "faiss_version": faiss.__version__,
                        "numpy_version": np.__version__,
                        "python": platform.python_version(),
                        "platform": platform.platform(),
                        "processor": platform.processor(),
                        "logical_cpu_count": os.cpu_count(),
                        "faiss_compile_options": str(faiss.get_compile_options()),
                        "vector_bundle_sha256": bundle_digest,
                        "bundle_info": bundle.info.model_dump(),
                        "held_out_test_queries_executed": False,
                        "implementation_sha256": measured,
                        "implementation_starting_revision": _git_output(root, "rev-parse", "HEAD"),
                        "workloads": sections,
                        "limitations": [
                            "labels await independent review; synthetic data is unlabeled",
                            "warm serial CPU searches; no production service/load measurements",
                            "serialized index + retained rerank vectors is not peak process RSS",
                            "SQ training uses corpus vectors only; no query/qrel calibration",
                            "small predeclared parameter sweep; no automatic production promotion",
                        ],
                        "production_database_or_vectors_written": False,
                    },
                )
            )
    if (
        measured != implementation_hash(root)
        or bundle_digest != hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        or dataset_digest != hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    ):
        raise ValueError("implementation or frozen inputs changed during index measurement")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for report_name, payload in payloads:
        path = output_dir / f"2026-12-21-{report_name}-study.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--prepare-bundle", action="store_true")
    parser.add_argument("--lesson", choices=("ann", "quantization", "both"), default="both")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--synthetic-rows", type=int, default=8192)
    parser.add_argument("--synthetic-queries", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.prepare_bundle:
            prepare_bundle(args.bundle, args.dataset)
        paths = run_studies(
            bundle_path=args.bundle,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            lesson=args.lesson,
            k=args.top_k,
            synthetic_rows=args.synthetic_rows,
            synthetic_queries=args.synthetic_queries,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Index study failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    for path in paths:
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
