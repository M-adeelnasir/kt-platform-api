"""Development-only reranking of frozen hybrid pools; never tune on reserved queries.

uv run --extra rerank python -m evals.reranking --output rerank-report.json
Replay: add --pools saved-pools.json (no embedding service required).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from ollama import ResponseError
from pydantic import BaseModel, ConfigDict, Field

from ai.reranker import (
    MODEL_ID,
    MODEL_REVISION,
    OnnxCrossEncoder,
    Reranker,
    RerankingError,
    rerank_candidates,
    verify_assets,
)
from config import get_settings
from evals.developer import DEFAULT_DATASET, DeveloperResult, score_question, summarize
from evals.developer_dataset import DeveloperDataset, build_passages, passage_judgments, sha256
from evals.embedding_models import PROFILES
from evals.hybrid import quality_changes, run_ablations
from evals.retrieval import _digest, _git_output, _implementation_hash
from vector.client import VectorMatch


class PoolHit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    score: float = Field(allow_inf_nan=False)
    metadata: dict[str, str | int | float | bool]


class QueryPool(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: str
    question: str
    retrieval_ms: float = Field(ge=0, allow_inf_nan=False)
    hits: list[PoolHit]


class FrozenPools(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    split: Literal["dev"] = "dev"
    dataset_sha256: str
    snapshot_sha256: str
    candidate_k: int = Field(ge=1, le=200)
    branch_candidate_k: int = Field(ge=1, le=500)
    rrf_constant: int = Field(ge=1)
    embed_model: str
    embed_digest: str
    producer_implementation_sha256: str
    pools: list[QueryPool]


def validate_pools(pools: FrozenPools, dataset: DeveloperDataset, dataset_hash: str) -> None:
    if pools.dataset_sha256 != dataset_hash or pools.snapshot_sha256 != dataset.snapshot_sha256:
        raise ValueError("pool dataset/snapshot differs from the frozen dataset")
    if pools.candidate_k > pools.branch_candidate_k:
        raise ValueError("hybrid branches must cover the reranking pool budget")
    expected = [(q.question_id, q.question) for q in dataset.questions if q.split == "dev"]
    if [(p.question_id, p.question) for p in pools.pools] != expected:
        raise ValueError("pool queries must exactly match development questions in order")
    valid_ids = {p.passage_id for p in build_passages(dataset)}
    for pool in pools.pools:
        ids = [h.id for h in pool.hits]
        if len(ids) > pools.candidate_k or len(ids) != len(set(ids)):
            raise ValueError("pool candidate budget exceeded or duplicate IDs")
        if not set(ids) <= valid_ids:
            raise ValueError("pool contains passage IDs outside the frozen corpus")


def evaluate_pools(
    dataset: DeveloperDataset,
    pools: FrozenPools,
    dataset_hash: str,
    reranker: Reranker,
    *,
    top_k: int = 5,
) -> dict[str, object]:
    validate_pools(pools, dataset, dataset_hash)
    if type(top_k) is not int or not 1 <= top_k <= pools.candidate_k:
        raise ValueError("final cutoff must be within candidate budget")
    corpus = build_passages(dataset)
    by_id = {p.passage_id: p for p in corpus}
    texts = {p.passage_id: p.text for p in corpus}
    questions = [q for q in dataset.questions if q.split == "dev"]
    methods: dict[str, list[DeveloperResult]] = {
        "candidate_pool": [],
        "hybrid": [],
        "reranked": [],
        "grade_oracle": [],
    }
    diagnostics = []
    for question, pool in zip(questions, pools.pools, strict=True):
        matches = [VectorMatch(h.id, h.score, h.metadata) for h in pool.hits]
        started = perf_counter()
        reranked = rerank_candidates(question.question, matches, texts, reranker, top_k=top_k)
        rerank_ms = (perf_counter() - started) * 1000
        qrels = passage_judgments(question, corpus, dataset.sources)
        # A labeled ranking upper bound within this pool, not a deployable method.
        oracle = sorted(matches, key=lambda m: -qrels.get(m.id, 0))[:top_k]
        variants = {
            "candidate_pool": (matches, pools.candidate_k, pool.retrieval_ms),
            "hybrid": (matches[:top_k], top_k, pool.retrieval_ms),
            "reranked": (reranked, top_k, pool.retrieval_ms + rerank_ms),
            "grade_oracle": (oracle, top_k, 0.0),
        }
        for name, (hits, cutoff, elapsed) in variants.items():
            methods[name].append(
                score_question(
                    question,
                    [by_id[m.id] for m in hits],
                    corpus,
                    dataset,
                    top_k=cutoff,
                    retrieval_ms=elapsed,
                )
            )
        diagnostics.append(
            {
                "question_id": question.question_id,
                "rerank_ms": rerank_ms,
                "input_candidates": len(matches),
                "window_counts": list(getattr(reranker, "window_counts", ())),
                "reranked_hits": [asdict(m) for m in reranked],
            }
        )
    return {
        "methods": {
            name: {
                "summary": summarize(rows),
                "results": [
                    {
                        **asdict(r),
                        "ranked_passages": [
                            p.model_dump(exclude={"text"}) for p in r.ranked_passages
                        ],
                    }
                    for r in rows
                ],
            }
            for name, rows in methods.items()
        },
        "paired_vs_hybrid": quality_changes(methods["hybrid"], methods["reranked"]),
        "diagnostics": diagnostics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model-path", type=Path, default=Path(".models/reranker/minilm-l6-v2"))
    parser.add_argument("--pools", type=Path, help="Replay existing frozen pools without Ollama")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        raw = args.dataset.read_text(encoding="utf-8")
        dataset = DeveloperDataset.model_validate_json(raw)
        implementation = _implementation_hash(root)
        if not 1 <= args.top_k <= 40:
            raise ValueError("final cutoff must be within the fixed 40-candidate budget")
        if args.pools:
            pool_raw = args.pools.read_text(encoding="utf-8")
            pools = FrozenPools.model_validate_json(pool_raw)
            pools_path = args.pools
        else:
            settings = get_settings()
            profile = PROFILES["nomic"]
            digest = _digest(settings.ollama_base_url, profile.model)
            result = run_ablations(dataset, profile.build(settings.ollama_base_url), top_k=40)
            if digest != _digest(settings.ollama_base_url, profile.model):
                raise ValueError("embedding artifact changed during candidate generation")
            pools = FrozenPools(
                dataset_sha256=sha256(raw),
                snapshot_sha256=dataset.snapshot_sha256,
                candidate_k=40,
                branch_candidate_k=40,
                rrf_constant=60,
                embed_model=profile.model,
                embed_digest=digest,
                producer_implementation_sha256=implementation,
                pools=[
                    QueryPool(
                        question_id=row.question_id,
                        question=row.question,
                        retrieval_ms=row.retrieval_ms,
                        hits=[PoolHit(**asdict(m)) for m in hits],
                    )
                    for row, hits in zip(
                        result.methods["hybrid"], result.hits["hybrid"], strict=True
                    )
                ],
            )
            pool_raw = pools.model_dump_json(indent=2) + "\n"
            pools_path = args.output.with_name(args.output.stem + "-pools.json")
        validate_pools(pools, dataset, sha256(raw))
        started = perf_counter()
        reranker = OnnxCrossEncoder(args.model_path)
        load_ms = (perf_counter() - started) * 1000
        report = evaluate_pools(dataset, pools, sha256(raw), reranker, top_k=args.top_k)
        if (
            implementation != _implementation_hash(root)
            or raw != args.dataset.read_text(encoding="utf-8")
            or reranker.asset_hashes != verify_assets(args.model_path)
        ):
            raise ValueError("implementation, dataset, or model assets changed during experiment")
        payload = {
            "schema_version": 1,
            "generated_at": datetime.now(UTC).isoformat(),
            "split": "dev",
            "review_status": dataset.review_status,
            "dataset_sha256": sha256(raw),
            "snapshot_sha256": dataset.snapshot_sha256,
            "pool_artifact": pools_path.name,
            "pool_sha256": sha256(pool_raw),
            "top_k": args.top_k,
            "candidate_k": pools.candidate_k,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "asset_hashes": reranker.asset_hashes,
            "limits": asdict(reranker.limits),
            "provider": "CPUExecutionProvider",
            "intra_op_threads": 2,
            "model_load_ms": load_ms,
            "model_file_bytes": (args.model_path / "onnx/model.onnx").stat().st_size,
            "runtime_versions": {
                name: version(name) for name in ("onnxruntime", "tokenizers", "numpy")
            },
            "implementation_sha256": implementation,
            "git_revision": _git_output(root, "rev-parse", "HEAD"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "latency_scope": "saved query retrieval + sequential reranking; first query is cold",
            "live_db_lexical_rebuild_model_load_and_generation_in_latency": False,
            "grade_oracle": "qrel-grade upper bound on nDCG within pool; not measured inference",
            **report,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not args.pools:
            pools_path.write_text(pool_raw, encoding="utf-8")
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except (
        ValueError,
        OSError,
        ConnectionError,
        httpx.HTTPError,
        ResponseError,
        RerankingError,
    ) as exc:
        print(f"Reranking benchmark failed: {exc}", file=sys.stderr)
        return 2
    print(f"Saved {args.output} and candidate pool {pools_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
