"""Compare ways of transforming a question before hybrid search, on development questions only.

uv run python -m evals.query_handling --model qwen2.5:3b --output report.json

Every variant is reported. Omit --model to run only the rule-based ones.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from ollama import Client

from ai.lexical import BM25Index, LexicalRecord, tokenize
from ai.retrieval import reciprocal_rank_fusion
from config import get_settings
from evals.developer import DEFAULT_DATASET, DeveloperResult, score_question, summarize
from evals.developer_dataset import DeveloperDataset, build_passages, sha256
from evals.embedding_models import PROFILES
from evals.hybrid import quality_changes
from evals.retrieval import _digest
from vector.client import InMemoryVectorStore, VectorMatch, VectorRecord

STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how if in into "
    "is it its of on or per same should so than that the their them then these they this those "
    "through to until versus was were what when where which while who whom whose why will with "
    "would you your not no any all each".split()
)
REWRITE_PROMPT = (
    "Rewrite the question about a Python codebase as 3 short search queries, one per line, with "
    "likely function, class or setting names. Output only the queries."
)
HYDE_PROMPT = (
    "Write a short Python code excerpt or docstring that would answer the question. "
    "Output only the excerpt."
)
_IDENTIFIER = re.compile(
    r"\b(?:[A-Za-z]+_\w+|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*|[A-Z]{2,}|\w+\.\w+)\b"
)
_SPLIT = re.compile(r",\s*(?:and\s+)?|\s+and then\s+|\s+and\s+|\s+versus\s+")

Rankings = list[list[VectorMatch]]


def keywords(question: str) -> str:
    """The question without common words; unchanged if nothing else would remain."""
    kept = [w for w in question.split() if re.sub(r"\W", "", w).casefold() not in STOPWORDS]
    return " ".join(kept) or question


def identifiers(question: str) -> str:
    return " ".join(_IDENTIFIER.findall(question))


def parts(question: str) -> list[str]:
    """Clauses of a compound question that each keep two content words, or none."""
    clauses = [p.strip(" ?.,") for p in _SPLIT.split(question)]
    useful = [c for c in clauses if sum(t not in STOPWORDS for t in tokenize(c)) >= 2]
    return useful if len(useful) > 1 else []


def query_lines(text: str, limit: int = 3) -> list[str]:
    lines = [line.strip("-*0123456789. `") for line in text.splitlines()]
    return [line for line in lines if line][:limit]


def variants(
    dense: Callable[[str], list[VectorMatch]],
    lexical: Callable[[str], list[VectorMatch]],
    generate: Callable[[str, str], str] | None,
) -> dict[str, Callable[[str], Rankings]]:
    def both(queries: list[str]) -> Rankings:
        return [ranking for q in queries for ranking in (dense(q), lexical(q))]

    def named(question: str) -> Rankings:
        found = identifiers(question)
        return [lexical(found)] if found else []

    methods: dict[str, Callable[[str], Rankings]] = {
        "hybrid": lambda q: both([q]),
        "keywords": lambda q: [dense(q), lexical(keywords(q))],
        "identifiers": lambda q: both([q]) + named(q),
        "keywords_and_identifiers": lambda q: [dense(q), lexical(keywords(q)), *named(q)],
        "split_question": lambda q: both([q, *parts(q)]),
    }
    if generate is not None:
        methods["model_rewrite"] = lambda q: both([q, *query_lines(generate(REWRITE_PROMPT, q))])
        methods["model_hypothetical_answer"] = lambda q: both(
            [q, generate(HYDE_PROMPT, q)[:2000].strip() or q]
        )
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Ollama model for the two generated variants")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = DEFAULT_DATASET.read_text(encoding="utf-8")
    dataset = DeveloperDataset.model_validate_json(raw)
    passages = build_passages(dataset)
    by_id = {p.passage_id: p for p in passages}
    questions = [q for q in dataset.questions if q.split == "dev"]
    url = get_settings().ollama_base_url
    profile = PROFILES["nomic"]
    embedder = profile.build(url)
    store, namespace = InMemoryVectorStore(), "query-study"
    for start in range(0, len(passages), 16):
        batch = passages[start : start + 16]
        vectors = embedder.embed_documents([p.text for p in batch])
        store.upsert(
            namespace,
            [VectorRecord(p.passage_id, v, {}) for p, v in zip(batch, vectors, strict=True)],
        )
    index = BM25Index(namespace, [LexicalRecord(p.passage_id, p.text, {}) for p in passages])
    client = Client(host=url, timeout=300)

    def generate(system: str, question: str) -> str:
        response = client.chat(
            model=args.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            options={"temperature": 0, "num_ctx": 2048, "num_predict": 160},
        )
        return str(response["message"]["content"])

    results: dict[str, list[DeveloperResult]] = {}
    methods = variants(
        lambda q: store.query(namespace, embedder.embed_query(q), top_k=40),
        lambda q: index.query(namespace, q, top_k=40),
        generate if args.model else None,
    )
    for name, method in methods.items():
        results[name] = []
        for question in questions:
            started = perf_counter()
            hits = reciprocal_rank_fusion(method(question.question), top_k=5)
            elapsed = (perf_counter() - started) * 1000
            results[name].append(
                score_question(
                    question,
                    [by_id[h.id] for h in hits],
                    passages,
                    dataset,
                    top_k=5,
                    retrieval_ms=elapsed,
                )
            )
        print(name, summarize(results[name])["passage_ndcg_at_k"], flush=True)
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "split": "dev",
        "review_status": dataset.review_status,
        "dataset_sha256": sha256(raw),
        "top_k": 5,
        "candidates_per_branch": 40,
        "embed_model": profile.model,
        "embed_digest": _digest(url, profile.model),
        "generation_model": args.model,
        "generation_digest": _digest(url, args.model) if args.model else None,
        "platform": platform.platform(),
        "methods": {name: summarize(rows) for name, rows in results.items()},
        "paired_vs_hybrid": {
            name: quality_changes(results["hybrid"], rows)
            for name, rows in results.items()
            if name != "hybrid"
        },
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
