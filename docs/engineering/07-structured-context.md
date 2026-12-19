# Lesson 7 — Search precise children, assemble bounded context

Milestone 5, first implementation slice. Updated: 2026-12-19.

Search and answer context have different jobs. A child chunk can match a precise identifier
while omitting the surrounding explanation. A title can help retrieval locate that chunk;
its parent can supply adjacent evidence after ranking. Measure these changes separately.

This slice implements deterministic title/Markdown section headers for BM25 and bounded
expansion of existing word-window children. It preserves their stored text and citation IDs.
It does not change embedding inputs, introduce generated summaries, or implement AST chunks.

## The live flow

```mermaid
flowchart LR
    D[Scoped DB children] --> H[Optional title and Markdown section search headers]
    H --> B[BM25]
    V[Unchanged dense vectors] --> R[RRF ranking]
    B --> R
    R --> S[Authoritative DB hydration]
    S --> X[Optional cross-encoder, still disabled by default]
    X --> A[Ranked child anchors]
    A --> P[Scoped sibling fetch within document and parent pair]
    P --> C[Fit anchors first, then siblings within byte and chunk budgets]
    C --> G[Original numbered passages and citation IDs]
```

`ai/context.py` owns search representations, parent membership, context assembly, and the
shared passage renderer. `data/repositories.py` owns scoped metadata/position reads;
`ai/rag.py` connects them to live requests. Both experiments and requests use the same
search-text and assembly helpers. All features default off; no re-embedding or DB migration
is required for this slice.

## Headers are search metadata

`SEARCH_CONTEXT_ENABLED=true` adds a bounded document title and, where available, a section
path before the original text **only in BM25's representation**. The stored child remains
unchanged. Dense vectors and the query are unchanged. Existing vectors can be used directly;
a future contextual-embedding experiment needs its own versioned index and migration.

Section extraction applies only when the document title or external ID ends in `.md` or
`.markdown`. It recognizes ATX headings, tracks their hierarchy at each child window's start,
and ignores headings inside backtick/tilde fences. This is a deliberately small Markdown
subset: no Setext, list/container parsing, or complete CommonMark interpretation. Python
comments are not treated as Markdown headings. Python symbols/sections await snapshot and
AST ingestion.

Before adding a section, the helper regenerates the normal 450/68 word windows from the
document's stored raw text and checks the child ordinal and text. Missing raw text, a legacy
chunking policy, or a stale child suppresses the section label; the title can still be used.
This check prevents attaching a section derived from a different stored layout. It does not
establish external-source freshness or immutable commit provenance.

Titles and sections are normalized and limited to 512 UTF-8 bytes each, with JSON string
escaping. Document metadata reads check workspace ownership on document/source/KB and the KB
ID. The query limits title length and Markdown source length in SQL before transferring rows.
The live adapter caps this work at 128 distinct scoped documents and 100,000 Markdown source
characters per document by default. A one-character overflow sentinel causes HTTP 503; no
partial Markdown prefix is silently parsed. Header capacity is checked before embedding calls.
The existing scoped child-corpus cap remains in force.

## Parents retain individually citable children

A parent in this first policy is a **pair of consecutive stored child ordinals** in one
document: `(0,1)`, `(2,3)`, and so on. Its diagnostic ID is
`<document_id>:pair-v1:<pair_index>`. It is a virtual grouping, not a new DB row or a Git
revision identifier. Existing word-window overlap remains; two child IDs may contain some
repeated text, and that repetition consumes the context budget.

After final ranking, the API requests the exact positions in each selected child's pair.
The repository repeats all chunk/document/source/KB scope checks. Vector-supplied parent or
document metadata is never used to choose neighbors. Missing siblings are valid. Expansion
does not cross documents, extend to the next pair, or recursively expand newly added siblings.

Accepted ranked children get priority. Only then can siblings use remaining space. Duplicate
IDs appear once; conflicting identities/ordinals are rejected. Added siblings have diagnostic
role `parent_context` and no independently measured retrieval score (the internal placeholder
is zero). They retain their original chunk and document IDs, text, title, and URL. A generated
citation to a sibling therefore resolves to that exact child, not an enlarged anchor snippet.

## The context budget is explicit

`CONTEXT_BUDGET_ENABLED=true` enables budget-only assembly. Parent expansion automatically
enforces the same budget even if that separate flag is false. Defaults are 16,384 UTF-8 bytes
and 12 unique children. The byte count includes every numbered passage, source label, title,
and separator through the same formatter used by the generation prompt.

Whole passages fit or are skipped. A skipped large anchor does not block a later small one;
its missing evidence is visible in the plan's skip reasons. Parents never displace fitting
anchors. If nothing fits, the existing grounded-answer path abstains without calling the LLM.
The logs record context byte/child/skip counts, not source content.

**Bytes are not model tokens.** This cap does not include system instructions, the question,
chat framing, or reserved output tokens, and does not guarantee fit in an arbitrary model's
token window. `LLM_NUM_CTX` is a separate setting. Exact generation-tokenizer accounting and
full-request admission remain open work. We do not rename a word/byte estimate as a token
limit. Source text is never cut to satisfy an estimated token count.

## Reproduce the controlled experiment

```powershell
uv run python -m evals.structured_context --output structured-context-dev.json
uv run pytest -q
uv run ruff check .
uv run mypy .
```

The runner embeds the frozen 79 original child passages once, builds raw/header BM25 indexes,
and runs only the 24 development questions. Twenty questions have positive labels and four
unanswerable questions are excluded from ranking averages. Six test questions remain reserved.
Labels are agent-checked; independent human review and additional pooled judgments remain open.

The frozen corpus contains Python files. Here, source paths serve as document titles, so
the measured header change is **path/title metadata only**. Markdown section handling is
covered by unit and real repository tests, not by a Markdown retrieval-quality benchmark.
Actual connector titles may be less informative than repository paths.

All four context variants share top five ranked anchors, 40 candidates per hybrid branch,
RRF constant 60, BM25 k1=1.2/b=0.75, and the same byte/chunk limits. The raw/header branches
have separate retrieval reports at k=5 and pool coverage at 40. Parent expansion does not
get a new nDCG ranking score; it gets context span coverage, relevant-passage recall, byte
counts, retained anchors, added siblings, and skip diagnostics. Compare context coverage at
the same maximum bytes, recognizing that actual consumed bytes can differ.

The pre-measurement reference is hybrid nDCG@5 0.8101 and span coverage@5 0.8833. Header
promotion requires non-regressing ranking plus review and deployment costs; expansion must
preserve fitting anchors and demonstrate its evidence/cost tradeoff. Deployment p95/resource
budgets have not been agreed, so these checks alone cannot enable a default rollout.

Reports pin dataset/snapshot hashes, embedding digest and prefixes, implementation hash,
parameters, original evidence coordinates, selected child IDs, virtual parents, roles, and
skip reasons. Query timing excludes live SQL and per-request lexical rebuilding; assembly
timing excludes DB sibling reads. One serial run is not a production load or answer-quality
result. Source-change guards abort if dataset, embedding artifact, or measured code changes.

See [ADR 0004](decisions/0004-structured-context.md) and the
[results index](results/README.md) for measurements and the default decision.
Headers tied nDCG@5 at 0.8101. Parent expansion left span coverage at 0.8833 while adding about
9.87% context bytes to raw assembly. These initial policies remain opt-in, with no claimed
quality improvement on this dataset.

## Try and roll back

For a local experiment, configure and restart:

```dotenv
RETRIEVAL_MODE=hybrid
SEARCH_CONTEXT_ENABLED=true
CONTEXT_BUDGET_ENABLED=true
PARENT_EXPANSION_ENABLED=true
CONTEXT_MAX_BYTES=16384
CONTEXT_MAX_CHUNKS=12
```

Keep `RERANK_ENABLED=false` to isolate these effects. Disable either context experiment
independently and restart. Dense mode requires headers disabled; parent expansion can run
with dense, lexical, or hybrid search. Disabling budget and expansion restores the prior
unbudgeted context assembly.

## Tests and teach-back

Tests cover UTF-8 boundaries and exact numbered rendering, whole-child skips, anchor priority,
deduplication and conflicting identities, parent pair/document boundaries, and non-recursion.
Heading tests cover hierarchy, overlap starts, fenced code, and stale source/window mismatch.
SQLite SQLAlchemy and FastAPI tests exercise scoped title/section discovery, bounded SQL text
reads, corrupt/foreign row exclusion, original sibling citations, capacity 503 before models,
and abstention when no passage fits. These are not PostgreSQL or Pinecone load tests.

The evaluator checks parity with existing raw hybrid retrieval, unchanged dense inputs,
development-only query selection, all four equal-budget variants, and real JSON report export.
Validation: 192 tests pass, repository-wide Ruff passes, and mypy passes for 100 source files.
Explain why a gain in context coverage does not imply a gain in nDCG or answer support. Trace
one citation to an added sibling. Predict what happens at a smaller byte budget and why a
missing passage in another file cannot be recovered through same-document parent expansion.

For context, [Anthropic's contextual retrieval study](https://www.anthropic.com/research/contextual-retrieval)
evaluates generated chunk context for both embeddings and BM25; our deterministic lexical
headers are a narrower experiment. The [CommonMark specification](https://spec.commonmark.org/0.31.2/)
defines the complete Markdown syntax; our heading helper does not implement its full parser.
