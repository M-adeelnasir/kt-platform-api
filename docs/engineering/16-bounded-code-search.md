# Lesson 16 — Bounded code search with original-source excerpts

Implemented: 2026-12-20. A lexical code-search slice of milestones 9/10, using milestone 3.

KT now searches current indexed Python source through a scoped API, CLI, and MCP tool.
It reuses the existing identifier-aware BM25 index and shared `retrieve_candidates` lexical
path. Search requests need no embedding, generation, reranker, or vector-service call.
The recorded smoke still uses actual embeddings to exercise repository publication.

## Query, ranking, and evidence

`GET /knowledge-bases/{kb_id}/code-search` accepts `query`, optional `source_id`, either
an exact `path` or directory `path_prefix`, and `top_k` from one to ten (default five).
Prefixes match directory boundaries: `src/code` includes `src/code/a.py`, not
`src/code_extra/a.py`. SQL wildcard characters are escaped; these inputs are literal paths,
not globs or regular expressions. Queries are trimmed and bounded to 256 characters and
64 expanded lexical tokens; empty/punctuation-only queries and internal control characters
are rejected. MCP typed input requires an integer `top_k`.

SQL applies workspace, KB, current ready repository snapshot, Python extension, source,
and path restrictions before materializing candidates. The engine validates all scoped
candidate evidence before ranking original text. A tampered unrelated candidate therefore
fails this request too. Missing/changed evidence between reads fails instead of producing
a mixed source view. Publication can advance after a response; current status describes
the observed view, not a permanent freshness guarantee.

BM25 uses the existing case-folded identifier tokens, including snake/camel components.
Matching is a ranked lexical union, not exact-phrase, Boolean, symbol, or runtime analysis.
Comments and strings can match. Scores are BM25 ranking diagnostics; their values are
neither probabilities nor comparable evidence of quality across differently filtered corpora.
Equal scores use stable chunk-ID ordering within a revision. Overlapping chunks can both
rank; no semantic deduplication or diversity model is introduced.

`kt-code-search-v1` returns the normalized request, `mode: python_bm25`, participating
source heads, scanned chunk count, ranked-match count, `has_more`, and matches. Every result
sets `complete: false`. `has_more` only describes additional lexical matches in this bounded
indexed corpus; there is no pagination cursor and no claim of repository-wide coverage.
Different sources can have different current commits; each hit carries its own source ID
and matching head. An empty result never proves that code or behavior is absent.

Each hit includes its score, chunk/document/source UUIDs, original text, exact commit/blob/
path/line/character reference, current status, and `excerpt_truncated`. The engine anchors
an excerpt near the first identifier contributing a query token, includes preceding
context, and caps it at 2,048 characters and 4,096 UTF-8 bytes. Cutting an incomplete final
UTF-8 character never changes retained text. The reference describes the clipped span;
fetching its chunk UUID returns the larger original source. Clipping clears symbol metadata
so a partial excerpt does not purport to contain a complete definition. A very long
identifier or multi-term query may need the full chunk for inspection.

## Interfaces and resource limits

MCP server version `1.2.0` adds the fifth read-only tool, `kt_search_code_v1(search)`, with
the same typed request/result. Existing contracts keep their versions. The shared async
client checks that the normalized request is echoed exactly; result validation checks
counts, positive finite scores, unique hit IDs, source heads, filters, and excerpt ranges.
GET-only routes, startup-bound API/KB scope, redirect rejection, and HTTP deadlines remain
unchanged. No installed agent/IDE configuration is altered.

```powershell
uv sync --extra verification --extra rerank --extra agents
uv run --no-sync python -m scripts.code_discovery --kb-id YOUR-KB-UUID search-code retrieve_candidates --source-id YOUR-SOURCE-UUID --path ai/retrieval.py --top-k 3
uv run --no-sync python -m scripts.code_discovery --kb-id YOUR-KB-UUID search-code retrieve_candidates --path-prefix ai
```

The engine admits at most 256 chunks, 32 documents, eight repository sources, 512 KiB of
total original source, 200,000 UTF-8 bytes per file, ten returned hits, and 64 KiB of result
JSON. Exceeding capacity returns 503; callers must narrow filters. Invalid queries/paths
return 422. Limits apply to the filtered indexed corpus, including nonmatching chunks:
silently prefiltering by query would change BM25 statistics and hide capacity omissions.
Document/byte checks occur after bounded SQL row materialization; these are not database
statement deadlines or a strict database-memory guarantee.

Only indexed Python chunks participate. Allowlist exclusions, empty/unindexed files,
other languages, historical revisions, and files outside the chosen filters remain outside
coverage. This is request-local lexical rebuilding, not a persistent code-search service.
The application's seeded-member identity remains an external-authentication/deployment gate.

## Real smoke and checks

The [pinned report](results/2026-12-20-code-search-smoke.json) captures `ai/retrieval.py` and
`evals/harness.py` at `5a590cd`, publishes ten AST chunks using real Nomic embeddings to
isolated storage, and exercises the real API plus official MCP client. The exact-file query
`retrieve_candidates` scans four chunks and ranks one match starting at line 50. Its clipped
excerpt equals the exact fetched original span. API/MCP results agree; directory-prefix
and missing-file checks also pass. Separate integration tests exercise the actual CLI.

Publication/retrieval take 6,069.48/86.11 ms. The full code-search smoke takes 481.19 ms,
including direct/MCP lookups, evidence reads, and path-filter checks. These are single
functional observations, not p50/p95, protocol overhead, scale, retrieval quality, or agent
task-success measurements. No answer generation or production DB/vector writes occur.

```powershell
uv run --no-sync python -m evals.snapshot_smoke --revision 5a590cd --include ai/retrieval.py --include evals/harness.py --chunking-policy git-python-ast450-v1 --question retrieve_candidates --code-query retrieve_candidates --code-path ai/retrieval.py --output docs/engineering/results/2026-12-20-code-search-smoke.json
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:9'
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync mypy .
```

Validation: 448 tests, Ruff, and mypy for 152 source files pass. New cases cover query/result
contracts, both chunk policies, deterministic ranking, current/history and KB/workspace
scope, literal directory boundaries/wildcards, filter-before-capacity behavior, corruption,
changed evidence views, Unicode clipping, API/CLI/MCP parity, and incorrect response echoes.

## Teach-back and next work

Compare an exact identifier query with camel/snake components. Explain why a comment can
rank without proving a definition, why filtered BM25 scores can change, and why scanned
chunks can exceed ranked matches. Fetch a clipped hit's full source and check its range.
Diagnose a 503 by narrowing filters without reinterpreting it as no matches.

Independent relevance labels, larger corpora, persistent indexing, lexical/dense/hybrid
code-search comparisons, pagination, a real IDE/LLM agent evaluation, teach-back, and
service/auth/statement-deadline/load gates remain open. Next, return to Patric's outstanding
performance request: a controlled ANN recall/quantization study against exact retrieval.
Existing generation/retrieval rollout defaults remain unchanged. See
[ADR 0013](decisions/0013-bounded-lexical-code-search.md) and
[the earlier BM25 lesson](05-hybrid-retrieval.md).
