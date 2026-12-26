"""Does embedding a file's path with its text find better passages? Development questions only.

uv run python -m evals.title_embeddings --output report.json
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from ai.context import embedding_text
from ai.lexical import BM25Index, LexicalRecord
from ai.retrieval import RetrievalMode, retrieve_candidates
from config import get_settings
from evals.developer import DEFAULT_DATASET, DeveloperResult, score_question, summarize
from evals.developer_dataset import DeveloperDataset, build_passages, sha256
from evals.embedding_models import PROFILES
from evals.hybrid import quality_changes
from evals.retrieval import _digest
from vector.client import InMemoryVectorStore, VectorRecord


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = DEFAULT_DATASET.read_text(encoding="utf-8")
    dataset = DeveloperDataset.model_validate_json(raw)
    passages = build_passages(dataset)
    by_id = {p.passage_id: p for p in passages}
    questions = [q for q in dataset.questions if q.split == "dev"]
    url, profile = get_settings().ollama_base_url, PROFILES["nomic"]
    embedder, store = profile.build(url), InMemoryVectorStore()
    for namespace, titled in (("text", False), ("titles", True)):
        for start in range(0, len(passages), 16):
            batch = passages[start : start + 16]
            vectors = embedder.embed_documents(
                [embedding_text(p.path, p.text) if titled else p.text for p in batch]
            )
            store.upsert(
                namespace,
                [VectorRecord(p.passage_id, v, {}) for p, v in zip(batch, vectors, strict=True)],
            )
    records = [LexicalRecord(p.passage_id, p.text, {}) for p in passages]
    indexes = {name: BM25Index(name, records) for name in ("text", "titles")}
    results: dict[str, list[DeveloperResult]] = {}
    modes: tuple[RetrievalMode, ...] = ("dense", "hybrid")
    for mode in modes:
        for namespace in ("text", "titles"):
            for top_k in (5, 8):
                rows = results.setdefault(f"{mode}_{namespace}_top{top_k}", [])
                for question in questions:
                    started = perf_counter()
                    hits = retrieve_candidates(
                        question.question,
                        embedder=embedder,
                        store=store,
                        namespace=namespace,
                        top_k=top_k,
                        mode=mode,
                        lexical_index=indexes[namespace] if mode == "hybrid" else None,
                    )
                    rows.append(
                        score_question(
                            question,
                            [by_id[h.id] for h in hits],
                            passages,
                            dataset,
                            top_k=top_k,
                            retrieval_ms=(perf_counter() - started) * 1000,
                        )
                    )
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "split": "dev",
        "review_status": dataset.review_status,
        "dataset_sha256": sha256(raw),
        "embed_model": profile.model,
        "embed_digest": _digest(url, profile.model),
        "platform": platform.platform(),
        "methods": {name: summarize(rows) for name, rows in results.items()},
        "titles_vs_text": {
            f"{mode}_top{k}": quality_changes(
                results[f"{mode}_text_top{k}"], results[f"{mode}_titles_top{k}"]
            )
            for mode in modes
            for k in (5, 8)
        },
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, metrics in payload["methods"].items():  # type: ignore[attr-defined]
        print(name, metrics["passage_recall_at_k"], metrics["passage_ndcg_at_k"])


if __name__ == "__main__":
    main()
