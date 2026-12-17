"""Retrieval-only fixture benchmark; no generation model, database, or cloud index.

    uv run python -m evals.retrieval --dataset ordinary --top-k 3 --output report.json

Existing fixtures judge one expected DOCUMENT per answerable question. These
scores are document-level proxies, not passage relevance or citation support.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx
from ollama import Client, ResponseError

from ai.chunking import OVERLAP_WORDS, WORDS_PER_CHUNK
from ai.embedder import Embedder
from ai.providers import get_embedder
from ai.retrieval import retrieve_candidates
from config import get_settings
from evals.corpus import CORPUS, FixtureDoc
from evals.corpus_hard import CORPUS_HARD
from evals.golden import GOLDEN, GoldenQ
from evals.golden_hard import GOLDEN_HARD
from evals.harness import NS, Chunker, build_fixture_index, default_chunker
from evals.metrics import RankingMetrics, score_ranking


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    answerable: bool
    expected_document: str | None
    ranked_chunks: list[str]
    ranked_documents: list[str]
    retrieval_ms: float
    metrics: RankingMetrics


@dataclass(frozen=True)
class RetrievalReport:
    top_k: int
    corpus_documents: int
    indexed_chunks: int
    index_ms: float
    results: list[RetrievalResult]

    def summary(self) -> dict[str, int | float | None]:
        scored = [r.metrics for r in self.results if r.metrics.recall is not None]

        def mean(values: list[float | None]) -> float | None:
            present = [v for v in values if v is not None]
            return statistics.fmean(present) if present else None

        latencies = sorted(r.retrieval_ms for r in self.results)
        return {
            "questions": len(self.results),
            "scored_questions": len(scored),
            "unanswerable_excluded": sum(not r.answerable for r in self.results),
            "document_recall_at_k": mean([m.recall for m in scored]),
            "document_precision_at_k": mean([m.precision for m in scored]),
            "document_mrr_at_k": mean([m.reciprocal_rank for m in scored]),
            "document_ndcg_at_k": mean([m.ndcg for m in scored]),
            "unjudged_document_slots": sum(r.metrics.unjudged_at_k for r in self.results),
            "retrieval_p50_ms": statistics.median(latencies) if latencies else None,
            "retrieval_p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1]
            if latencies
            else None,
        }


def run_retrieval_eval(
    *,
    top_k: int = 3,
    corpus: list[FixtureDoc] | None = None,
    golden: list[GoldenQ] | None = None,
    embedder: Embedder | None = None,
    chunker: Chunker = default_chunker,
) -> RetrievalReport:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    docs = CORPUS if corpus is None else corpus
    questions = GOLDEN if golden is None else golden
    doc_ids = {d.doc_id for d in docs}
    if len(doc_ids) != len(docs):
        raise ValueError("corpus document IDs must be unique")
    for question in questions:
        if question.answerable and question.expect_doc not in doc_ids:
            raise ValueError(f"answerable question needs an expected corpus document: {question}")
        if not question.answerable and question.expect_doc is not None:
            raise ValueError("unanswerable questions must not declare an expected document")

    provider = get_embedder() if embedder is None else embedder
    started = perf_counter()
    store, context = build_fixture_index(chunker, docs, provider)
    index_ms = (perf_counter() - started) * 1000
    results: list[RetrievalResult] = []
    for question in questions:
        started = perf_counter()
        matches = retrieve_candidates(
            question.question, embedder=provider, store=store, namespace=NS, top_k=top_k
        )
        # A document can occupy multiple chunk slots. Score its first occurrence once.
        documents = list(dict.fromkeys(context[m.id].document_id for m in matches))
        elapsed_ms = (perf_counter() - started) * 1000
        relevance = {question.expect_doc: 1} if question.expect_doc is not None else {}
        results.append(
            RetrievalResult(
                question=question.question,
                answerable=question.answerable,
                expected_document=question.expect_doc,
                ranked_chunks=[m.id for m in matches],
                ranked_documents=documents,
                retrieval_ms=elapsed_ms,
                metrics=score_ranking(documents, relevance, k=top_k),
            )
        )
    return RetrievalReport(top_k, len(docs), len(context), index_ms, results)


def _digest(base_url: str, model: str) -> str:
    name = model if ":" in model else f"{model}:latest"
    for installed in Client(host=base_url, timeout=10).list().models:
        if installed.model == name and installed.digest:
            return installed.digest
    raise ValueError(f"embedding model {name!r} is not installed in Ollama")


def _implementation_hash(root: Path) -> str:
    paths = [root / "pyproject.toml", root / "uv.lock"]
    for directory in ("ai", "config", "evals", "vector"):
        paths.extend((root / directory).rglob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _git_output(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ordinary", "hard"), default="ordinary")
    parser.add_argument("--top-k", type=int, default=3, help="chunk candidate and metric cutoff")
    parser.add_argument(
        "--output", type=Path, help="save configuration, metrics, and query rankings"
    )
    args = parser.parse_args(argv)
    docs, questions = (CORPUS, GOLDEN) if args.dataset == "ordinary" else (CORPUS_HARD, GOLDEN_HARD)
    settings = get_settings()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        digest = _digest(settings.ollama_base_url, settings.embed_model)
        source_hash = _implementation_hash(root)
        report = run_retrieval_eval(top_k=args.top_k, corpus=docs, golden=questions)
        if digest != _digest(settings.ollama_base_url, settings.embed_model):
            raise ValueError("embedding model changed during the benchmark; discard this run")
        if source_hash != _implementation_hash(root):
            raise ValueError("implementation changed during the benchmark; discard this run")
        status = _git_output(root, "status", "--porcelain")
        dataset = {"corpus": [asdict(d) for d in docs], "golden": [asdict(q) for q in questions]}
        payload = {
            "schema_version": 1,
            "generated_at": datetime.now(UTC).isoformat(),
            "dataset": args.dataset,
            "dataset_sha256": hashlib.sha256(
                json.dumps(dataset, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
            "git_revision": _git_output(root, "rev-parse", "HEAD"),
            "working_tree_dirty": status != "" if status is not None else None,
            "implementation_sha256": source_hash,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "embed_model": settings.embed_model,
            "embed_model_digest": digest,
            "embed_dim": settings.embed_dim,
            "query_prefix": "search_query: ",
            "document_prefix": "search_document: ",
            "chunker": {"name": "word_window", "words": WORDS_PER_CHUNK, "overlap": OVERLAP_WORDS},
            "retriever": "dense_cosine_exact_in_memory",
            "judgment_unit": "document",
            "judgment_limits": "one expected document per answerable question; others unjudged",
            "latency_scope": (
                "serial query embedding + exact search + document mapping; no generation"
            ),
            "summary": report.summary(),
            "report": asdict(report),
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8"
            )
    except (ConnectionError, httpx.HTTPError, ResponseError, ValueError, OSError) as exc:
        print(f"Retrieval benchmark failed: {exc}", file=sys.stderr)
        return 2

    print(f"{args.dataset}: DOCUMENT-level proxies, k={args.top_k}; no answer generation")
    for name, value in report.summary().items():
        print(f"  {name}: {value if value is not None else 'unscored'}")
    if args.output:
        print(f"Report saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
