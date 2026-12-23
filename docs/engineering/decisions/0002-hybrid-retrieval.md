# ADR 0002 — Add bounded hybrid retrieval with an opt-in rollout

Date: 2026-12-17. Status: implemented. The default was changed to hybrid by
[ADR 0016](0016-hybrid-retrieval-default.md); the per-request index rebuild below is superseded.

## Decision

Provide BM25 lexical search and dense+BM25 reciprocal rank fusion in the live oracle's shared
retrieval path. Retain `RETRIEVAL_MODE=dense` as the checked-in default and rollback. Operators
can explicitly enable `hybrid` or `lexical` for a bounded KB. The initial lexical backend reads
committed, scoped Postgres chunks and builds an application-side BM25 index for each request.

This avoids a second persistent index and its synchronization protocol while we learn which
retrieval changes help. It incurs per-request corpus fetch and index construction costs; it is
not our final backend for large corpora or high concurrency. `LEXICAL_MAX_CHUNKS=5000` bounds
the corpus, not latency. Requests above that limit fail with HTTP 503 rather than silently
changing the corpus or retrieval algorithm. A live Postgres load study is still required.

## Controlled development result

The [three-way report](../results/2026-12-17-hybrid-dev-k5.json) uses the frozen 79-passage
developer corpus, Nomic digest `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`,
the same 24 development questions, and five final passages. Twenty questions are scored and four
unanswerable questions are excluded from ranking means. Six test questions remain unqueried.
Each hybrid branch has a 40-candidate budget; BM25 k1=1.2/b=0.75 and RRF constant 60 were fixed
before measurement. No labels or hyperparameters were tuned after seeing the results.

| Measure at k=5 | Dense | BM25 | Hybrid RRF |
| --- | --- | --- | --- |
| Passage Recall | 0.7083 | 0.8500 | 0.8750 |
| Passage MRR | 0.6433 | 0.7725 | 0.8375 |
| Passage nDCG | 0.6176 | 0.7484 | 0.8101 |
| Annotated positive-span coverage | 0.7167 | 0.8583 | 0.8833 |
| Fixture query p50 / p95, ms | 77.87 / 104.76 | 0.34 / 0.80 | 77.35 / 86.01 |

Hybrid improves nDCG for nine questions, regresses for one, and ties for ten; mean paired delta
is +0.1925. BM25 alone improves nine, regresses three, and ties eight. Dense quality reproduces
the previous Nomic baseline. These are exploratory development measurements with incomplete,
agent-authored judgments; independent review and larger evaluation coverage remain pending.

Embedding/vector-index construction took 97.04 seconds. BM25 construction took 280.99 ms once
for the fixture corpus. Query timing excludes live SQL fetches, per-request lexical rebuilding,
hydration, answer generation, and grading. Live hybrid requests pay the rebuild cost; the very
small lexical fixture query timings are not API latency. Different mode order/cache state and
machine workload prevent interpreting the hybrid p95 observation as a production speedup.

## Error analysis and evidence

For `kt-013` (stale connector content), the needed `core/connectors.py` passage ranked sixth
in dense retrieval and ninth in lexical retrieval. Neither branch returned it at final k=5.
RRF over the larger branch pools promotes it to rank 2 and recovers the annotated evidence.
This illustrates why branch candidate budget and final context size are separate controls.

The hybrid regression is `kt-008` (word-window defaults). It retains the directly supporting
450/68 constants at rank 1, but drops a grade-1 ingestion-call context passage that dense search
had at rank 3. The label-based nDCG/coverage drop does not establish that an answer became false;
no generation evaluation was run.

`kt-024` (document uniqueness and scoping) exposes a remaining ranking failure: BM25 returns
the relevant repository passage at rank 2, but fused top five drop it. Thus useful evidence
exists in the hybrid candidate union and may benefit from the planned cross-encoder stage.
Transaction ownership (`kt-009`) and seeded identity (`kt-019`) still have partial span coverage.
Do not tune to these examples and then label their results held-out.

## Isolation, operational behavior, and validation

Both lexical scoring statistics and candidate membership are filtered by scope. SQL reads and
post-ranking hydration check chunk/document/source/KB workspace ownership and the KB ID.
Namespace mismatches fail explicitly. Bad vector metadata cannot bypass DB ownership checks.
Lexical-only mode does not contact an embedder or vector service. Hybrid dense-service errors
propagate; only a legitimate empty lexical match list preserves dense order through fusion.

All 144 tests, repository-wide Ruff, and mypy over 91 source files passed. Tests include real
SQLAlchemy queries and FastAPI calls against SQLite with copied JSON-compatible test DDL;
AI/vector services are stubbed. The real Nomic ablation and JSON report export also completed.
This does not establish PostgreSQL/Pinecone integration behavior or deployment capacity.

Next: evaluate a cross-encoder on fixed candidate pools, measure candidate recall separately
from final ranking, and retain the same development/test discipline. Before broadly enabling
hybrid, measure full API p50/p95 including DB fetch/build under deployment load, review labels,
and select a persistent or safely cached lexical backend if the request budget requires it.
