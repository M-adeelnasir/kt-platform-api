"""Development-only 2x2 experiment: lexical headers and parent expansion.

uv run python -m evals.structured_context --output structured-context.json
Dense embeddings, source windows, qrels, top-k and context limits stay fixed.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx
from ollama import ResponseError

from ai.context import PARENT_SIZE, EvidenceChunk, SearchDocument, plan_context, search_texts
from ai.embedder import Embedder
from ai.lexical import BM25Index, LexicalRecord
from ai.retrieval import retrieve_candidates
from config import get_settings
from evals.developer import DEFAULT_DATASET, DeveloperResult, score_question, summarize
from evals.developer_dataset import DeveloperDataset, build_passages, sha256
from evals.embedding_models import PROFILES
from evals.hybrid import quality_changes
from evals.retrieval import _digest, _git_output, _implementation_hash
from vector.client import InMemoryVectorStore, VectorRecord


@dataclass(frozen=True)
class ContextExperiment:
    retrieval: dict[str, list[DeveloperResult]]
    pools: dict[str, list[DeveloperResult]]
    contexts: dict[str, list[dict[str, object]]]
    index_ms: float
    lexical_build_ms: dict[str, float]


def run_context_eval(
    dataset: DeveloperDataset,
    embedder: Embedder,
    *,
    top_k: int = 5,
    candidate_k: int = 40,
    max_bytes: int = 16384,
    max_chunks: int = 12,
) -> ContextExperiment:
    if not 1 <= top_k <= candidate_k or candidate_k > 200 or max_bytes < 1 or max_chunks < 1:
        raise ValueError("invalid retrieval or context budget")
    questions = [q for q in dataset.questions if q.split == "dev"]
    if not questions:
        raise ValueError("development split is empty")
    corpus = build_passages(dataset)
    passages = {p.passage_id: p for p in corpus}
    ordinals: dict[str, int] = defaultdict(int)
    children = []
    for passage in corpus:
        children.append(
            EvidenceChunk(
                passage.passage_id,
                passage.path,
                ordinals[passage.path],
                passage.text,
                passage.path,
            )
        )
        ordinals[passage.path] += 1
    evidence = {c.id: c for c in children}
    documents = {s.path: SearchDocument(s.path, s.path) for s in dataset.sources}
    # This frozen corpus contains Python only: path/title headers, no Markdown section claim.
    texts = {"raw": {c.id: c.text for c in children}, "headers": search_texts(children, documents)}
    namespace = f"structured_context_{dataset.snapshot_sha256}"
    store = InMemoryVectorStore()
    started = perf_counter()
    for offset in range(0, len(corpus), 32):
        batch = corpus[offset : offset + 32]
        vectors = embedder.embed_documents([p.text for p in batch])
        store.upsert(
            namespace,
            [
                VectorRecord(p.passage_id, vector, {"path": p.path})
                for p, vector in zip(batch, vectors, strict=True)
            ],
        )
    index_ms = (perf_counter() - started) * 1000
    indexes, build_ms = {}, {}
    for name, representations in texts.items():
        started = perf_counter()
        indexes[name] = BM25Index(
            namespace,
            [LexicalRecord(c.id, representations[c.id], {"path": c.document_id}) for c in children],
        )
        build_ms[name] = (perf_counter() - started) * 1000
    retrieval: dict[str, list[DeveloperResult]] = {name: [] for name in texts}
    pools: dict[str, list[DeveloperResult]] = {name: [] for name in texts}
    contexts: dict[str, list[dict[str, object]]] = {
        "raw": [],
        "headers": [],
        "raw_parent": [],
        "headers_parent": [],
    }
    for name in texts:
        for question in questions:
            started = perf_counter()
            matches = retrieve_candidates(
                question.question,
                embedder=embedder,
                store=store,
                namespace=namespace,
                top_k=candidate_k,
                mode="hybrid",
                lexical_index=indexes[name],
                candidate_k=candidate_k,
                rank_constant=60,
            )
            elapsed_ms = (perf_counter() - started) * 1000
            ranked = [passages[m.id] for m in matches]
            retrieval[name].append(
                score_question(
                    question,
                    ranked[:top_k],
                    corpus,
                    dataset,
                    top_k=top_k,
                    retrieval_ms=elapsed_ms,
                )
            )
            pools[name].append(
                score_question(
                    question,
                    ranked,
                    corpus,
                    dataset,
                    top_k=candidate_k,
                    retrieval_ms=elapsed_ms,
                )
            )
            anchors = [evidence[m.id] for m in matches[:top_k]]
            for expand in (False, True):
                started = perf_counter()
                plan = plan_context(
                    anchors, children, expand=expand, max_bytes=max_bytes, max_chunks=max_chunks
                )
                assembly_ms = (perf_counter() - started) * 1000
                scored = score_question(
                    question,
                    [passages[c.id] for c in plan.chunks],
                    corpus,
                    dataset,
                    top_k=max(1, len(plan.chunks)),
                    retrieval_ms=0,
                )
                contexts[name + ("_parent" if expand else "")].append(
                    {
                        "question_id": question.question_id,
                        "answerable": question.answerable,
                        "context_evidence_coverage": scored.evidence_coverage,
                        "context_passage_recall": scored.metrics.recall,
                        "rendered_bytes": plan.rendered_bytes,
                        "children": len(plan.chunks),
                        "anchors_retained": sum(role == "matched" for role in plan.roles.values()),
                        "parents_added": sum(
                            role == "parent_context" for role in plan.roles.values()
                        ),
                        "assembly_ms": assembly_ms,
                        "anchor_ids": [c.id for c in anchors],
                        "selected_ids": [c.id for c in plan.chunks],
                        "roles": plan.roles,
                        "parent_ids": plan.parent_ids,
                        "skipped": plan.skipped,
                    }
                )
    return ContextExperiment(retrieval, pools, contexts, index_ms, build_ms)


def summarize_context(rows: list[dict[str, object]]) -> dict[str, float | int | None]:
    def mean(key: str) -> float | None:
        values = [float(value) for r in rows if isinstance(value := r[key], (int, float))]
        return statistics.fmean(values) if values else None

    return {
        "questions": len(rows),
        "mean_evidence_coverage": mean("context_evidence_coverage"),
        "mean_passage_recall": mean("context_passage_recall"),
        "mean_rendered_bytes": mean("rendered_bytes"),
        "max_rendered_bytes": max(
            (value for r in rows if isinstance(value := r["rendered_bytes"], int)),
            default=0,
        ),
        "mean_children": mean("children"),
        "mean_parents_added": mean("parents_added"),
        "mean_anchors_retained": mean("anchors_retained"),
        "mean_assembly_ms": mean("assembly_ms"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=40)
    parser.add_argument("--max-bytes", type=int, default=16384)
    parser.add_argument("--max-chunks", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        if (
            not 1 <= args.top_k <= args.candidate_k <= 200
            or min(args.max_bytes, args.max_chunks) < 1
        ):
            raise ValueError("invalid retrieval or context budget")
        raw = args.dataset.read_text(encoding="utf-8")
        dataset = DeveloperDataset.model_validate_json(raw)
        profile = PROFILES["nomic"]
        base_url = get_settings().ollama_base_url
        digest, implementation = _digest(base_url, profile.model), _implementation_hash(root)
        result = run_context_eval(
            dataset,
            profile.build(base_url),
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            max_bytes=args.max_bytes,
            max_chunks=args.max_chunks,
        )
        if (
            digest != _digest(base_url, profile.model)
            or implementation != _implementation_hash(root)
            or raw != args.dataset.read_text(encoding="utf-8")
        ):
            raise ValueError(
                "embedding artifact, implementation, or dataset changed during evaluation"
            )
        payload = {
            "schema_version": 1,
            "generated_at": datetime.now(UTC).isoformat(),
            "split": "dev",
            "dataset_sha256": sha256(raw),
            "snapshot_sha256": dataset.snapshot_sha256,
            "review_status": dataset.review_status,
            "embed_model": profile.model,
            "embed_digest": digest,
            "embed_dim": profile.dimensions,
            "document_prefix": profile.document_prefix,
            "query_prefix": profile.query_prefix,
            "embedding_truncate": False,
            "dense_representation": "original child text, unchanged",
            "lexical_headers": "path/title only; Python corpus has no Markdown sections",
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "rrf_constant": 60,
            "bm25": {"k1": 1.2, "b": 0.75},
            "parent_size": PARENT_SIZE,
            "max_context_bytes": args.max_bytes,
            "max_context_chunks": args.max_chunks,
            "context_budget_scope": "UTF-8 bytes of numbered context, titles, and separators",
            "generation_prompt_and_tokenizer_budget_measured": False,
            "index_ms": result.index_ms,
            "lexical_build_ms": result.lexical_build_ms,
            "retrieval_latency_scope": "query embedding + search/fusion; excludes DB/build",
            "context_assembly_latency_includes_db": False,
            "implementation_sha256": implementation,
            "git_revision": _git_output(root, "rev-parse", "HEAD"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "retrieval": {
                name: {
                    "summary_at_k": summarize(rows),
                    "pool_summary_at_candidate_k": summarize(result.pools[name]),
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
                for name, rows in result.retrieval.items()
            },
            "paired_headers_vs_raw": quality_changes(
                result.retrieval["raw"], result.retrieval["headers"]
            ),
            "contexts": {
                name: {"summary": summarize_context(rows), "results": rows}
                for name, rows in result.contexts.items()
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, ConnectionError, httpx.HTTPError, ResponseError) as exc:
        print(f"Structured-context evaluation failed: {exc}", file=sys.stderr)
        return 2
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
