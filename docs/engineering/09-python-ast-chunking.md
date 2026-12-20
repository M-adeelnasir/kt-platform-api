# Lesson 9 — AST-aware Python children and semantic parents

Milestone 5, code-structure slice. Updated: 2026-12-20.

Repository snapshots now support a second, explicit chunking policy:
`git-python-ast450-v1`. It keeps original Python layout and source coordinates, separates
top-level definitions, and splits classes at direct method/nested-class boundaries. The
existing `git-utf8-words450-overlap68-v1` policy remains the default and rollback reference.

This is structural retrieval, not language-server reference resolution or proof of behavior.
It parses source without importing or executing it. Nested/local/conditional definitions
are not a complete symbol index; those belong to the later developer-discovery milestone.

## Representation and boundaries

```mermaid
flowchart LR
    F[Committed Python file + source identity] --> A[Python 3.12 AST]
    A --> D[Top-level functions/classes and module gaps]
    D --> M[Class header and direct method/nested-class segments]
    M --> L[Pack complete source lines within child caps]
    L --> C[Raw child text + exact original source spans]
    C --> I[Versioned snapshot index]
    I --> R[Rank child anchors]
    R --> P[Optional same-scope parent members]
    P --> B[Existing evidence byte/chunk budget]
```

`ai/code_chunking.py` implements the policy. Functions and async functions form parent
scopes. A top-level class forms one parent scope; its class header and direct methods are
separate child segments. Qualified names such as `Repository.get` describe direct members.
Module imports, comments, and statements between definitions become separate module groups.
Comments are retained; they are not automatically attributed to a nearby definition.

Oversized segments are split by physical lines at up to 450 words / 16,384 UTF-8 bytes per
child, without overlap. Children do not cross their parent scope. A single line that exceeds
the child caps is rejected rather than sliced. Splitting a large definition can still divide
a statement or multiline string: exact layout does not mean each child is independently
parseable or executable. Full original source remains available through its citation.

AST parsing is fixed to Python 3.12 grammar. Defaults cap source at 200,000 UTF-8 bytes and
the resulting tree at 10,000 nodes. Invalid/unsupported syntax and parser/size failures reject
the policy before publication; there is no silent fallback for a Python file. Other supported
file types deliberately retain word-window behavior under the repository strategy.
These bounds are not a process sandbox or a strict parser CPU/memory guarantee. Production
ingestion of untrusted repositories still needs worker resource/isolation controls.

Python AST columns are UTF-8 byte offsets, whereas our persisted source offsets are Unicode
code points. We use AST line bounds and original physical-line offsets rather than treating
byte columns as string indices. Decorator start lines are included. BOM, CRLF, CR-only source,
and non-ASCII text have explicit tests; public line coordinates retain the existing LF-based
source-reference convention. Source text is never rewritten to make offsets match.

## Versioning and publication

The manifest records the chosen policy, which changes its digest. The source's existing JSON
configuration pins `chunking_policy` alongside its repository and embedding identity. Existing
source records without that key retain the word policy. Switching the policy of an existing
feed is rejected; use a separate experimental KB/source/index instead of mixing representations.
This slice needs no additional schema migration beyond the snapshot migration from Lesson 8.

Publication uses the existing staging/index/active-pointer flow. AST parse/admission failure
occurs before publishing rows or vectors. Existing source IDs, commit/blob references, UUID
derivation, update/restore behavior, and original-source lookup remain in force.

For AST Python children, source verification regenerates the policy and checks ordinal, raw
text, and exact span in addition to the prior identity/hash checks. Citation references now
include `chunking_policy` and an optional server-derived `symbol`. Neither comes from the
LLM's free-form output. Non-Python children and old word-policy records keep their prior
whitespace-normalized representation.

## Semantic parents in the live path

`core/source_structure.py` reconstructs policy-bound membership from scoped documents and
their stored source text, with request-local document caches. Parent IDs contain the document
identity and original scope bounds. They cannot cross files or indexed commits. Legacy/word
sources keep the earlier ordinal-pair policy.

When parent expansion is enabled, the server fetches exact authorized child positions in the
matched scope. It then uses the existing assembly helper: fitting anchors first, unique
siblings afterward, no recursive expansion, and unchanged original citation IDs. The default
`CONTEXT_MAX_PARENT_CHILDREN=64` limits a parent group's candidate read. Exceeding it returns
503 before generation. The final 16,384-byte / 12-child context cap can omit some members;
this is bounded context expansion, not a promise to include an entire large class.

When search headers are explicitly enabled, AST symbols can also be added to the lexical
representation. They do not rewrite stored evidence or dense embedding inputs. The first
chunking experiment leaves those headers and the reranker disabled to isolate structure.

## Compare chunkers without changing the labels

The development experiment includes three representations over the same frozen files:

| Variant | Body and boundaries | Why include it |
| --- | --- | --- |
| Legacy words | Existing normalized 450-word / 68-overlap windows | Continuity with the previous baseline |
| Raw lines | Original physical lines, 450 words / 16 KB, no overlap | Control for layout and line packing |
| Python AST | Original layout, same caps, no overlap, definition/method boundaries | Structural policy under test |

AST children are often smaller despite identical maximum caps. We report child counts and
mean sizes; these are not equal-size or equal-byte retrieval results just because k=5.
All three use the same Nomic artifact, prefixes, hybrid branch k=40, RRF=60, and BM25 settings.
Exact identical embedding texts are deduplicated only inside this experiment; this is not
the persistent, tenant-aware embedding cache planned for the performance milestone.

The 24 development questions run; 20 have positive labels and four unanswerable items are
excluded from ranking averages. Six test questions remain reserved. No labels are rewritten
to fit the AST boundaries. Independent human review and a larger pooled relevance set remain
open requirements.

Whole-span passage judgments can unfairly miss evidence split across new children. The
primary measure is therefore **complete source-span union coverage**: the selected original
intervals must collectively cover every non-whitespace part of a labeled span. Partial
evidence and duplicated fragments do not earn completion. We also record the reciprocal
rank where the first positive span becomes complete, using the original child ranking.
These remain source-presence measures, not citation entailment or code-execution checks.

File MRR/nDCG are separate coarse diagnostics. Relevant source files are fixed across
chunkers; unique file paths are taken from the first five child hits. A wrong section of a
relevant file can score positively here. These file metrics must not be presented as the
earlier passage nDCG@5 or used to conceal poor exact-span coverage.

Each representation also compares anchors-only and parent-expanded context at the same
maximum evidence bytes and child count. Reports retain spans, source IDs, parent groups,
selected children, and skip reasons. AST parent sizes in the frozen corpus must fit the
default live membership cap before the experiment runs.

## Reproduce and inspect

```powershell
uv run pytest -q
uv run ruff check .
uv run mypy .
uv run python -m evals.code_chunking --output code-chunking-dev.json
uv run python -m scripts.repository_snapshot --repo . --repository-key kt-ast --include ai --chunking-policy git-python-ast450-v1
```

For a separate experimental source, add the same `--publish --workspace-id <uuid> --kb-id
<uuid>` arguments as Lesson 8, then reuse the returned source ID for updates. Apply the pending
snapshot migration before using the updated application. Keep credentials in local environment
configuration, not in command bodies or chat. Word-policy publication remains the default.

The [development result](results/2026-12-20-code-chunking-dev-k5.json) and
[ADR 0006](decisions/0006-python-ast-chunking.md) record measured gains, regressions, and the
default decision. All timings are serial observations; query search excludes live DB, AST
reconstruction, per-request index building, generation, and concurrent load. Parser/index
work is recorded separately. No production p95 or answer-quality claim follows.
The first AST result regresses source-span coverage@5 from 0.8833 to 0.4750, with zero
coverage wins, eleven losses, and nine ties. Keep word windows as the default. AST's mean
child is only 43.82 words, so fixed-k search supplies much less context; definition boundaries
alone are not a retrieval improvement.

## Learning and remaining limits

Trace one method from Git blob to raw child to parent members to an original-source citation.
Explain why complete source coverage can improve while a coarse file metric stays unchanged.
Compare the same query's code amount, selected scopes, and context byte cost across variants.
Predict the effect of adding symbol headers before running that separate experiment.

Still open: nested/conditional symbol discovery and resolved references, exact generation
token budgets, human label review, AST worker isolation, PostgreSQL/vector readiness and load,
and semantic claim verification. AST structure supplies evidence boundaries; it does not
prove that a claim is supported or that the code runs as described.
Validation: 263 tests, repository-wide Ruff, and mypy over 115 source files pass. The
[real-model AST smoke](results/2026-12-20-ast-snapshot-smoke.json) separately demonstrates
committed source capture, AST publication, live retrieval, and exact original-source lookup
using isolated storage. The configured application DB remains unchanged pending its valid login.

Primary reference: [Python 3.12 AST documentation](https://docs.python.org/3.12/library/ast.html).
