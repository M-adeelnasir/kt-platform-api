# Dense retrieval baseline — 2026-12-13

These are real local Ollama embedding runs over the existing synthetic fixture corpora. There is
no answer generation, Postgres, Pinecone, hybrid search, or reranker in these measurements. Runs
were serial, in the order shown below, using the default 450-word windows and 68-word overlap.

| Dataset / cutoff | Scored / total questions | Expected-document Recall@k | Document MRR@k | Document nDCG@k | Query p50 ms | Query p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| [Ordinary / 1](2026-12-13-ordinary-k1.json) | 11 / 14 | 0.9091 | 0.9091 | 0.9091 | 47.93 | 80.06 |
| [Ordinary / 3](2026-12-13-ordinary-k3.json) | 11 / 14 | 0.9091 | 0.9091 | 0.9091 | 43.11 | 68.63 |
| [Hard / 1](2026-12-13-hard-k1.json) | 13 / 15 | 0.7692 | 0.7692 | 0.7692 | 45.05 | 55.24 |
| [Hard / 3](2026-12-13-hard-k3.json) | 13 / 15 | 1.0000 | 0.8718 | 0.9048 | 41.42 | 48.43 |

All scores are document-level proxies, not passage quality or factual support. Each scored
question has exactly one expected document. Other retrieved documents are unjudged; the JSON
reports expose that count and the limited-label Precision@k as well. Three ordinary and two hard
questions are labeled unanswerable and excluded from ranking averages. They are still retrieved
for timing; no abstention performance is measured by this runner.

## What the results actually tell us

The ordinary corpus has **five documents and five chunks**. The hard corpus has **three documents
and three chunks** with this chunker. At k=3, the hard run returns the entire corpus for every
question. Its perfect recall is therefore a saturation artifact, not proof of strong retrieval.
The lower MRR and nDCG still expose ordering errors, but this tiny corpus cannot validate a
production retrieval design. The existing "hard" label does not guarantee a demanding benchmark.

The ordinary miss at both cutoffs is:

> What two jobs must never run at the same time, and why?

Expected document: `gotchas`, which explicitly says the reconciler and `monthly-export` contend
on a database lock. The k=3 ranking is `runbook`, `contacts`, `decisions`; the needed document is
missing. This is a useful candidate-recall failure to revisit in later experiments. A reranker
limited to those three candidates cannot recover the missing evidence.

Three hard questions have low-ranked expected sources at k=3:

| Question | Expected document rank |
| --- | --- |
| What Elasticsearch index does catalog-search use? | 3 |
| What is the product catalog cache TTL? | 2 |
| What was the root cause of the auth token storm (INC-4502)? | 2 |

We inspected the source text for these questions; it contains the expected facts. That is an
initial error analysis, not a complete review of all possible relevant documents or passages.
Do not tune to these examples and then present performance on them as held-out results.

## Reproducibility and limits

Model: `nomic-embed-text:latest`, configured dimension 768, with `search_document:` and
`search_query:` prefixes. The resolved model digest for all four runs is:

```text
0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f
```

The source hash for all runs is:

```text
aa7251500cfb3b955ba1928a3c103eb0ce2f1d468568cc46d0a44da13f58f790
```

The reports identify a dirty working tree at starting git revision `77ed967`; that revision alone
does not contain this implementation. Preserve the accompanying code. The JSON files also retain
full dataset hashes, Python/platform, UTC timestamps, model identity, chunking configuration,
per-query results, and indexing time. Source hashes cover the evaluation/search implementation,
configuration, and lockfile, not the complete machine environment.

Each query timing includes embedding, in-memory exact search, and document mapping. Indexing and
generation are excluded. The query model can be warmed by the preceding indexing step. We did
not control cold/warm caches, other machine workloads, or repeated-run variance; no hardware
resource or throughput study was performed. With only 14/15 samples, p95 is especially unstable
(nearest rank picks the maximum here). These figures are observations, not production SLOs or
evidence that k=3 is faster than k=1.

The next evaluation slice must add many more distractors, stable source-span judgments, multiple
relevant passages, developer questions, and a held-out split. Keep this small fixture benchmark
as a diagnostic regression check, and use the developer baseline for model/retriever decisions.

Validation for this implementation: 68 tests passed; repository-wide Ruff passed; mypy passed
for 78 source files. See [Lesson 2](../02-retrieval-evaluation.md) for formulas, policies, and commands.

## Developer passage baseline — recorded 2026-12-13

The [development report](2026-12-13-developer-dev-k5.json) evaluates the frozen KT source
snapshot: 54 Python files, 79 passages, and 24 development questions. Twenty questions have
positive evidence judgments; four unanswerable questions are excluded from ranking averages.
The six reserved test questions have not been queried. Labels were checked by Codex against
source; independent human review remains pending.

| Metric at k=5 | Measured value |
| --- | --- |
| Passage Recall | 0.7083 |
| Passage Precision under incomplete judgments | 0.1800 |
| Passage MRR | 0.6433 |
| Passage nDCG | 0.6176 |
| Annotated positive-span coverage | 0.7167 |
| Query p50 / p95 | 93.72 / 160.59 ms |
| Embedding and index insertion | 99.07 s |

This uses Nomic with the same digest as the earlier runs and exact in-memory search. The corpus
and judgment unit differ from the prose fixtures, so their scores are not an improvement
comparison. Unjudged passages receive zero gain but are not established negatives; review
candidate pools before using these figures for a final model choice.

Dense search misses labeled evidence for `kt-005` (out-of-range citation behavior), `kt-011`
(embedding defaults), `kt-013` (stale connector content), and `kt-024` (document uniqueness and
scoping). It partially covers the cross-file evidence for transactions, queued ingestion, source
polling, and seeded request identity. These are development diagnostics, not held-out findings.

See [Lesson 3](../03-developer-dataset.md) for span mapping, overlap effects, and review limits.
The dataset implementation passed 91 tests, Ruff, and mypy over 82 source files. The first run
exposed a JSON-export bug; it was fixed and regression-tested before this successful report
was saved. Timings are a single serial observation with uncontrolled cache/machine state.
