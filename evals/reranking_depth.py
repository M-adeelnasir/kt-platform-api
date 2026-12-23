"""Compare reranking depth and ordering on frozen development pools; no embedding service needed.

uv run --extra rerank python -m evals.reranking_depth --output report.json

Every declared variant is reported. The variants are fixed here rather than chosen from results.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

from ai.reranker import OnnxCrossEncoder, Reranker, RerankLimits
from evals.developer import DEFAULT_DATASET, DeveloperResult, score_question, summarize
from evals.developer_dataset import DeveloperDataset, build_passages, sha256
from evals.hybrid import quality_changes
from evals.reranking import FrozenPools, validate_pools

DEFAULT_POOLS = Path("docs/engineering/results/2026-12-19-reranking-dev-k5-pools.json")
DEPTHS = (10, 20, 40)
RANK_CONSTANT = 60


def orderings(scores: list[float], depth: int) -> dict[str, list[int]]:
    """Candidate positions by model score, and by RRF of model rank with retrieval rank.

    RRF of two rankings ties whenever a pair swaps ranks, so both tie policies are reported.
    """
    positions = range(min(depth, len(scores)))
    by_model = sorted(positions, key=lambda i: (-scores[i], i))
    model_rank = {position: rank for rank, position in enumerate(by_model, 1)}

    def gain(i: int) -> float:
        return 1 / (RANK_CONSTANT + i + 1) + 1 / (RANK_CONSTANT + model_rank[i])

    return {
        "cross_encoder": by_model,
        "fused_ties_by_retrieval": sorted(positions, key=lambda i: (-gain(i), i)),
        "fused_ties_by_model": sorted(positions, key=lambda i: (-gain(i), model_rank[i])),
    }


def evaluate(
    dataset: DeveloperDataset, pools: FrozenPools, reranker: Reranker, *, top_k: int = 5
) -> dict[str, object]:
    corpus = build_passages(dataset)
    by_id = {p.passage_id: p for p in corpus}
    questions = [q for q in dataset.questions if q.split == "dev"]
    methods: dict[str, list[DeveloperResult]] = {"hybrid": []}
    elapsed: dict[int, list[float]] = {depth: [] for depth in DEPTHS}
    for question, pool in zip(questions, pools.pools, strict=True):
        ranked = {"hybrid": list(range(min(top_k, len(pool.hits))))}
        for depth in DEPTHS:
            texts = [by_id[h.id].text for h in pool.hits[:depth]]
            started = perf_counter()
            scores = reranker.score(question.question, texts)
            elapsed[depth].append((perf_counter() - started) * 1000)
            for name, order in orderings(scores, depth).items():
                ranked[f"{name}@{depth}"] = order[:top_k]
        for name, order in ranked.items():
            methods.setdefault(name, []).append(
                score_question(
                    question,
                    [by_id[pool.hits[i].id] for i in order],
                    corpus,
                    dataset,
                    top_k=top_k,
                    retrieval_ms=pool.retrieval_ms,
                )
            )
    return {
        "methods": {name: summarize(rows) for name, rows in methods.items()},
        "paired_vs_hybrid": {
            name: quality_changes(methods["hybrid"], rows)
            for name, rows in methods.items()
            if name != "hybrid"
        },
        "rerank_ms_median": {str(d): median(v) for d, v in elapsed.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", type=Path, default=DEFAULT_POOLS)
    parser.add_argument("--model-path", type=Path, default=Path(".models/reranker/minilm-l6-v2"))
    parser.add_argument("--runtime", choices=("onnxruntime", "openvino"), default="onnxruntime")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = DEFAULT_DATASET.read_text(encoding="utf-8")
    dataset = DeveloperDataset.model_validate_json(raw)
    pool_raw = args.pools.read_text(encoding="utf-8")
    pools = FrozenPools.model_validate_json(pool_raw)
    validate_pools(pools, dataset, sha256(raw))
    # Slow models still finish the study; the live path keeps its own deadline.
    reranker = OnnxCrossEncoder(
        args.model_path, runtime=args.runtime, limits=RerankLimits(timeout_seconds=600)
    )
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "split": "dev",
        "review_status": dataset.review_status,
        "dataset_sha256": sha256(raw),
        "pool_artifact": args.pools.name,
        "pool_sha256": sha256(pool_raw),
        "model_id": reranker.spec.model_id,
        "model_revision": reranker.spec.revision,
        "asset_hashes": reranker.asset_hashes,
        "depths": DEPTHS,
        "rank_constant": RANK_CONSTANT,
        "runtime": args.runtime,
        "platform": platform.platform(),
        "intra_op_threads": 2,
        **evaluate(dataset, pools, reranker),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
