# ADR 0006 — Keep AST definition chunks experimental after a retrieval regression

Date: 2026-12-20. Status: implemented behind an explicit source policy; default promotion declined.

## Decision

Support `git-python-ast450-v1` for versioned Python snapshots, with raw source layout,
definition/method boundaries, server-derived symbols, and same-scope parent expansion.
Retain the existing word-window policy as the publication default. The first AST policy
regresses retrieval evidence coverage substantially on the frozen development set and must
not replace the current search representation by default.

The structural component is still useful for exact code/source exploration and future
discovery tools. That functional utility is separate from evidence that a naive definition
index improves natural-language repository Q&A. No reranker or symbol headers were enabled
in this experiment, and no policy was retuned after inspecting its results.

## Controlled development experiment

The [report](../results/2026-12-20-code-chunking-dev-k5.json) uses the frozen 54-file source
snapshot, unchanged judgments, Nomic digest/prefixes, hybrid branch k=40, RRF=60, and final
five child hits. Only 24 development questions run: 20 scored, four unanswerable excluded.
Six reserved test questions remain unqueried. Independent label review remains pending.

| Measure | Legacy word windows | Raw line packing | Python AST |
| --- | --- | --- | --- |
| Corpus children | 79 | 78 | 436 |
| Mean child words | 263.34 | 244.92 | 43.82 |
| Complete source-span union coverage@5 | 0.8833 | 0.8333 | 0.4750 |
| First complete positive-span MRR@5 | 0.8375 | 0.8333 | 0.5267 |
| Coarse file MRR within five child hits | 0.9250 | 0.8917 | 0.8500 |
| Coarse file nDCG within five child hits | 0.8896 | 0.8540 | 0.7977 |
| Anchors-only context span coverage | 0.8833 | 0.8333 | 0.4750 |
| Parent-expanded context span coverage | 0.8833 | 0.8333 | 0.4750 |
| Mean anchors-only rendered bytes, all 24 | 13537.21 | 13876.63 | 4253.38 |
| Mean expanded rendered bytes, all 24 | 14873.75 | 14774.08 | 5099.71 |

AST has zero coverage wins, eleven losses, and nine ties against legacy windows, a mean
coverage change of −0.4083. Its children are about six times smaller on average and produce
more candidate competition. At fixed k=5, much less source text reaches the context.
Parent expansion adds an average 2.75 children but no additional labeled span completions.
The common maximum context budget is 16,384 UTF-8 bytes / 12 children; actual consumed bytes
differ. Equal maximum chunk caps or k do not establish equal evidence amount.

Span-union coverage counts a label only when the selected original intervals collectively
cover all its non-whitespace content, avoiding a requirement that every annotation fit in one
new child. Duplicate and partial fragments cannot complete a span. The metric still measures
source presence, not semantic support. File metrics are deliberately named coarse: a wrong
function in a relevant file can earn file gain. They are not the previous passage nDCG@5.

## Failure analysis

- `kt-001` falls from full coverage to zero. AST retrieves `answer_question`, the module
  preamble, and other KB-related definitions, but misses the short namespace/KB-filter span
  inside `retrieve`. Having the right file is insufficient.
- `kt-005` also falls 1 → 0. The prompt/preamble, output type, and generation helper rank,
  while the annotated out-of-range citation checks in `_parse_answer` are absent.
- `kt-007` retrieves `VectorRecord`, the ingestion preamble, and vector query methods but
  not the vector metadata construction in `ingest_text`, losing the required evidence.

These are ranking/representation failures, not just annotations split between adjacent
children. Same-function/class expansion cannot recover a relevant function in another scope
that was never selected. Smaller boundaries alone did not supply the contextual cues the
retrievers needed. Unjudged hits still require human review; no generated answers were scored.

Next structural experiments should independently test symbol/module context and selection
under a matched byte budget. They should keep this failed baseline and the reserved test
discipline, rather than relabeling a development-tuned result as held-out performance.

## Implementation and validation

The parser preserves exact original spans, includes decorator starts, and handles top-level
functions/async functions/classes plus direct class members. Larger segments split on complete
lines within 450 words / 16 KB; individual oversized lines are rejected. Parsing has 200 KB
source and 10,000-node admission bounds. These are not a process sandbox, type checker,
reference resolver, or guarantee that each extracted child can execute independently.

The source configuration pins its policy; pre-existing sources without a policy key remain
word-versioned. No new SQL columns are required beyond the pending snapshot migration.
AST lookup regenerates structure and validates ordinal/raw body/span. Semantic parent reads
repeat scope checks and enforce a default 64-member limit; final context uses the existing
anchor-first byte/chunk budget. Headers can include symbols when explicitly enabled, but
that is a separate, unmeasured retrieval variation here.

Validation: 263 tests pass, Ruff passes, and mypy passes for 115 source files. Tests cover
Unicode/BOM/CRLF, decorators, method boundaries, large functions, syntax/node/size failures,
non-execution, source coverage, semantic parents, original-source citations through the API,
legacy-policy compatibility, frozen labels, development-only queries, and report export.
The [real AST smoke](../results/2026-12-20-ast-snapshot-smoke.json) captures committed
`ai/chunking.py` at `3ddeb928996fef51aba3f4baaf2a7afd51cf3f6b`, publishes six AST children
in isolated SQLite/in-memory storage, and exercises actual Nomic/live retrieval/source lookup.
It generates no answer and writes no application DB or persistent vectors.

Representation construction took 397.10 ms and embedding/indexing 288.52 s for 582 unique
input texts across all variants. Exact-text vectors are deduplicated within the experiment,
not cached persistently. AST search p50/p95 is 111.13/119.64 ms versus legacy 60.98/71.81 ms
in this serial in-memory observation. Live DB, structure reconstruction, lexical rebuilding,
generation, concurrent load, and repeated-run variability are excluded. No SLO follows.

Local application migration still requires the valid PostgreSQL connection requested from
the user; no credentials have appeared in `.env` or Windows environment settings during this
run. The snapshot migration must be applied before using the updated API. PostgreSQL execution,
concurrency/readiness, generation token budgets, and independent semantic evaluation remain
open rollout gates. See [AST chunking](../09-python-ast-chunking.md).
