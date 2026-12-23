# ADR 0016 — Make hybrid retrieval the default and keep reranking off

Date: 2026-12-23. Status: accepted for local and development use. Changes the default chosen in
[ADR 0002](0002-hybrid-retrieval.md); its retrieval design is unchanged.

## Decision

`RETRIEVAL_MODE` defaults to `hybrid`: dense and BM25 candidates fused with RRF. BM25 indexes are
reused in process until the knowledge base's content revision changes. When a knowledge base has
more than `LEXICAL_MAX_CHUNKS` chunks, hybrid answers from dense search alone and records it.
`RETRIEVAL_MODE=dense` remains the rollback, and needs no migration or re-embedding.

`RERANK_ENABLED` stays false. [ADR 0017](0017-reranker-selection.md) later selects a better model.

## Why hybrid

ADR 0002 measured a clear gain and deferred the default because the index was rebuilt for every
request and never measured on PostgreSQL. Both are now addressed.

| At k=5, 20 scored development questions | Dense | Hybrid |
| --- | --- | --- |
| Passage Recall | 0.7083 | 0.8750 |
| Passage MRR | 0.6433 | 0.8375 |
| Passage nDCG | 0.6176 | 0.8101 |
| nDCG by question | | 9 better, 1 worse, 10 equal |

The [load report](../../operations/results/2026-12-23-retrieval-load.json) runs the live `retrieve`
path on PostgreSQL 16 with two CPU cores. Times are p50 / p95 in milliseconds.

| Chunks | Dense | Hybrid, index rebuilt | Hybrid, index reused | Hybrid reused, 4 concurrent |
| --- | --- | --- | --- | --- |
| 500 | 6.8 / 8.0 | 122 / 135 | 14.9 / 18.3 | 38 / 51 |
| 2,500 | 6.2 / 8.3 | 553 / 1083 | 18.1 / 21.3 | 60 / 94 |
| 5,000 | 6.7 / 7.7 | 1091 / 1624 | 31.6 / 49.5 | 93 / 121 |

Query embedding (about 72 ms p50 for Nomic in ADR 0001), the vector service, reranking, generation,
and HTTP are excluded. Vectors are stand-ins and passages repeat, so this measures cost, not quality.
Rebuilt figures come from five requests each. Tables were analyzed after loading; without planner
statistics the same queries took about ten times longer.

The first question after a content change, or after a process restart, pays the rebuild. Each worker
process keeps its own cache, bounded by `LEXICAL_CACHE_MAX_CHUNKS` in total.

## Why the cache key is safe

Every write path that changes chunks or document titles advances `content_revision` in the same
transaction. The key is workspace, knowledge base, revision, chunk count, and header mode. The
revision is read before the chunks, so a concurrent commit can only make an index newer than its
key. Hits are hydrated again from current, scoped rows, and answer publication still checks the
revision. A direct SQL edit that skips the revision would not be noticed until the next change.

## Why reranking stays off

The [depth study](../results/2026-12-23-reranking-depth.json) replays the frozen candidate pools
through `ms-marco-MiniLM-L6-v2` at three depths, ordering by model score alone and by RRF of the
model and retrieval ranks. Depths and orderings were fixed before measurement. RRF of two rankings
ties whenever two passages swap ranks; the second tie policy was added after the first run showed
the result depended on it.

| nDCG@5 (hybrid 0.8101) | Depth 10 | Depth 20 | Depth 40 |
| --- | --- | --- | --- |
| Model score | 0.7298 | 0.7491 | 0.7704 |
| Fused, ties to retrieval | 0.8204 | 0.8182 | 0.8182 |
| Fused, ties to model | 0.7682 | 0.7660 | 0.7660 |
| Median scoring time | 2.9 s | 5.7 s | 11.5 s |

Model order alone is worse at every depth. The fused gain is at most 0.01 and reverses to a loss of
about 0.04 when ties are broken the other way, so it is not evidence of an improvement, and it costs
seconds per question. This rejects one small web-passage model, not the reranking stage. The stage
remains in the live path behind its flag for the next candidate.

## Consequences

- Questions with exact identifiers now match without configuration.
- A knowledge base over the budget loses BM25, not availability. `LEXICAL_OVERFLOW=fail` restores
  the previous 503. The `lexical_over_budget` trace counter shows when it happens.
- Larger corpora still need a persistent lexical backend.
- Labels remain unreviewed and the reserved test questions remain unqueried.
