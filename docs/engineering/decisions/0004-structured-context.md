# ADR 0004 — Keep search headers and bounded parent expansion experimental

Date: 2026-12-19. Status: first slice implemented; default enablement declined on current evidence.

## Decision

Provide independently configurable deterministic BM25 headers and post-ranking parent
expansion. Reuse existing children, dense embeddings, source IDs, and database tables.
Keep `SEARCH_CONTEXT_ENABLED`, `PARENT_EXPANSION_ENABLED`, and `CONTEXT_BUDGET_ENABLED`
false by default. This slice demonstrates scoped context assembly and provides measured
experiments; the frozen development set does not show a retrieval-quality reason to enable it.

Headers use document titles and a restricted Markdown heading hierarchy derived from matching
stored source windows. They affect BM25 only. A parent is a virtual pair of consecutive
ordinals within one document, not a semantic/AST section or a new evidence record. Siblings
are fetched through authoritative scope checks and remain separately citable original chunks.
Accepted anchors have priority, expansion is non-recursive, and whole chunks fit or are skipped.

The initial context cap is 16,384 UTF-8 bytes / 12 children, including numbered source labels
and separators. This is a hard evidence-size cap, not an exact generation-tokenizer budget
or a limit on the complete prompt. Exact token accounting, semantic/code parents, source
revision identity, and deployment performance remain open work.

## Controlled development result

The [report](../results/2026-12-19-structured-context-dev-k5.json) freezes the same 54 files,
79 original child passages, Nomic digest, prefixes, and relevance labels as previous runs.
It embeds original bodies once and runs two hybrid search variants: raw BM25 and title-header
BM25. Each branch has 40 candidates, fusion constant 60, and final k=5. Each ranked list then
feeds budget-only and parent-expanding assembly at identical maximum bytes/children.

Only 24 development questions run: 20 scored, four unanswerable excluded from ranking means.
Six reserved test questions remain unqueried. Independent label review and more complete pooled
judgments remain pending. The frozen corpus is Python-only: measured headers use paths as
titles. Markdown section correctness is tested separately; Markdown retrieval quality is not.

| Measure | Raw | Headers | Raw + parents | Headers + parents |
| --- | --- | --- | --- | --- |
| Retrieval nDCG@5 before assembly | 0.8101 | 0.8101 | Same raw ranking | Same header ranking |
| Retrieval Recall@5 before assembly | 0.8750 | 0.8750 | Same raw ranking | Same header ranking |
| Annotated context span coverage | 0.8833 | 0.8833 | 0.8833 | 0.8833 |
| Relevant-passage recall in context | 0.8750 | 0.8750 | 0.8750 | 0.8750 |
| Mean rendered context bytes, all 24 | 13537.21 | 13605.71 | 14873.75 | 14876.42 |
| Maximum rendered bytes | 16165 | 16187 | 16165 | 16187 |
| Mean retained anchors | 4.8333 | 4.8750 | 4.8333 | 4.8750 |
| Mean added siblings | 0 | 0 | 0.5417 | 0.5000 |

Raw retrieval exactly reproduces the previous hybrid quality baseline. Headers have zero
nDCG wins/losses and 20 ties; two queries change their ordered anchor IDs without changing
labeled ranking scores. Pool recall@40 is 0.9750 and span coverage@40 is 0.9833 for both.
Parents add approximately 9.87% more context bytes to raw assembly without labeled recovery.
This does not establish that the additional, mostly unjudged material is useless for answering.

Four raw anchors and three header anchors are skipped by the byte budget across 120 input
anchor slots. They are unjudged under current labels; unchanged coverage does not prove that
dropping them has no answer-quality cost. No parent displaces a fitting anchor. The maximum
budget is held fixed, not actual output length; expanded contexts usually consume more bytes.

## Failure analysis

- `kt-008`: the missing `core/ingest.py` evidence is in another document, absent from the
  selected anchors. Same-document parent expansion cannot reach it.
- `kt-009`: the missing `data/db.py` transaction evidence is also in another unselected file.
  Parent expansion does not solve the previously observed candidate recall ceiling.
- `kt-019`: the repository identity passage is in an unselected document; adding a settings
  sibling supplies no additional labeled evidence for that question.
- `kt-024`: the relevant `data/models.py` child at ordinal 1 is a permitted sibling, but it
  exceeds the remaining byte budget. The relevant repository child is ordinal 2; the selected
  repository anchor is ordinal 0, placing them in different parent pairs. Neither is added.

The raw parent policy adds 13 sibling passages across the 24 queries. All are unjudged for
their corresponding questions. These are diagnostics for reviewing labels, budgets, and parent
boundaries, not proof that all structural retrieval or richer contextual embeddings fail.
The pair size, byte limit, and header policy were fixed before measurement; they were not
retuned to recover these examples after inspecting results.

## Costs, validation, and remaining gates

Original-body embedding/indexing took 85.21 s. Raw/header lexical index construction took
136.24/89.00 ms once; build order, caches, and background conditions are uncontrolled, so
the difference is not a speedup claim. Fixture query p50/p95 is 66.71/83.35 ms (raw) and
65.42/71.88 ms (headers). Mean in-memory assembly is below 0.1 ms per variant.
Timings exclude live scoped SQL, document/Markdown reads, lexical reconstruction, sibling
fetches, model generation, peak RAM, and concurrent load. These are not API latency SLOs.

Validation: 192 tests pass, repository-wide Ruff passes, and mypy passes for 100 source files.
Tests cover exact UTF-8 budgeting/rendering, immutable child bodies, source/window mismatch,
Markdown fence/hierarchy behavior, deterministic parent boundaries, anchor priority and
deduplication, real scoped SQL, original sibling citations through FastAPI, capacity failures,
and empty-budget abstention before generation. Evaluator tests verify old raw-ranking parity,
unchanged dense inputs, reserved-query exclusion, equal limits, and JSON export. SQLite and
stubbed AI integration tests do not establish PostgreSQL/Pinecone deployment capacity.

Before promotion: independently review pooled labels, add documents/questions where section
and parent context matter, agree on full-request token/resource/latency budgets, and measure
deployment load. Versioned source snapshots are the next dependency for exact commit/blob/
path/line evidence, freshness, and later AST-aware children/parents. Keep this first structural
slice distinct from completion of all milestone 5 learning and rollout gates.

See [Lesson 7](../07-structured-context.md) for commands, settings, limits, and review exercises.
