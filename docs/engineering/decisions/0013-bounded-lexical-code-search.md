# ADR 0013 — Reuse scoped BM25 for bounded Python code search

Date: 2026-12-20. Status: accepted for local development; quality/scale/deployment gates open.

## Decision

Expose `kt-code-search-v1` through the scoped API, GET-only CLI, and fifth MCP tool on server
version `1.2.0`. Search current indexed Python chunks with the existing identifier-aware
BM25 index and shared lexical retrieval engine. Apply source/path filters in SQL before
capacity checks and lexical statistics. Validate original evidence before ranking.

Return scored hits with source heads and exact, bounded original excerpts. Keep complete
coverage false; report scanned chunks separately from positive ranked matches and expose
`has_more` only within the scanned corpus. Bound queries, candidates, documents, sources,
bytes, hit counts, and serialized output; fail explicitly on capacity/integrity errors.

## Rationale and alternatives

BM25 supplies inspectable identifier/text discovery without introducing model or service
availability into a read-only tool. The existing engine is measured and shared with live
retrieval. Dense/hybrid and cross-encoder components remain available in the broader
application, but this tool needs its own labeled comparisons before adding their latency,
resource, and failure costs. Reusing an unchanged ranker avoids an unmeasured ranking tweak.

Substring prefiltering by query would alter the BM25 corpus/statistics and conceal omitted
candidates. Filter explicitly by scope/path, then admit or reject the whole bounded corpus.
Preserve original coordinates when clipping rather than returning normalized chunk text
under an inaccurate full-source citation. A score or text mention is not a definition,
reference-resolution result, semantic support assessment, or execution proof.

## Validation and costs

The [real Git/Nomic/API/MCP smoke](../results/2026-12-20-code-search-smoke.json) captures two
files and ten AST chunks at `5a590cd`. Exact-path search scans four chunks, ranks one hit,
and returns a clipped span matching fetched current source. Directory/missing-path checks
and API/MCP equality pass. The complete search section takes 481.19 ms once; this is a
functional observation, not a performance or quality comparison. Separate tests exercise
actual API/CLI/MCP parity. All 448 tests, Ruff, and mypy (152 source files) pass locally.

Each request rebuilds a bounded lexical index and revalidates source: up to 256 chunks,
32 files, eight sources, 512 KiB total source, and 200,000 bytes per file. Output is at most
ten hits and 64 KiB of JSON, with 2,048-character/4,096-byte excerpts. This favors a small
reviewable implementation over scale. SQL row bounds do not establish statement deadlines
or a strict pre-materialization byte bound. Overlapping chunks can occupy multiple ranks.

## Follow-up

Keep the existing application rollout defaults. Add independent code-search labels and
controlled comparisons before stronger quality claims or model-backed tool modes. Persistent
indexing, pagination, other languages/history, actual user identity, service load/deadlines,
an IDE/LLM agent demo, and Adeel's teach-back remain open. Return next to the explicit
ANN/quantization performance study, using exact retrieval as a measured reference. See
[Lesson 16](../16-bounded-code-search.md).
