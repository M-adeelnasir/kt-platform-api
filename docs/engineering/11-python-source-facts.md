# Lesson 11 — Verify a small class of code claims directly from source

Implemented: 2026-12-20. Extends milestone 7 with syntax checks, not execution checks.

The prose verifier correctly refuses to treat an NLI score as evidence that code executes
correctly. This slice makes two narrower questions answerable: where a Python definition
appears, and which scalar literal default its source declares for a parameter. Both can
be checked from a bounded AST without running the repository.

## The useful boundary

The server constructs a catalogue from current, provenance-checked Python evidence. The
generation model selects a catalogue ID; the server supplies the answer text. A response
may contain prose claims, which still use NLI, and these source facts, which do not.

```json
{
  "claims": [
    {"kind": "source_fact", "fact_id": "sf_<64 hexadecimal characters>", "citations": [1]}
  ],
  "abstained": false
}
```

A source-fact claim has no `text` field and exactly one citation. Adding a free-text
assertion makes it invalid. The chosen ID must belong to that cited chunk's server catalogue;
its repository, commit, blob, path, source hash, policy, and range must match. Unknown IDs,
wrong citations, old revisions, and unprovenanced evidence cannot support the claim.

The server renders a sentence such as:

> Source `ai/retrieval.py` at commit `<commit>` (lines 24-46) declares parameter
> `rank_constant` of `reciprocal_rank_fusion` with the literal default `60`.

The actual response carries the full commit and exact character/line coordinates. Its
`claims[].source_fact` includes operation, symbol, optional parameter, source reference,
and the server-generated text. The usual citation still points to the original chunk
source endpoint. The fact's narrower range lies wholly inside that chunk.

This sentence describes a declaration at a commit. It does not claim that a caller uses
the default, a decorator preserves it, a later assignment leaves it bound, or a request
succeeds. The model cannot append any of those assertions to a source-fact answer.

## Implementation path

```mermaid
flowchart LR
  A[Scoped current repository chunks] --> B[Verify source provenance]
  B --> C[Read same scoped document]
  C --> D[Bounded Python AST]
  D --> E[Catalogue facts fully inside each chunk]
  E --> F[Model selects fact ID and citation]
  F --> G[Validate ID and source binding]
  G --> H[Render server fact text with commit and location]
```

`ai/source_facts.py` parses original UTF-8 text with Python 3.12 grammar. It indexes direct
module definitions and direct class members, including async methods and nested classes.
It omits conditional definitions and nested local functions. Duplicate qualified names
are omitted, including members beneath duplicate class names. This is a request-local
syntax index, not an import resolver, language server, or persistent cross-file symbol index.

Defaults align the last positional defaults with positional-only/ordinary arguments and
match keyword-only arguments to their defaults. Supported values are `None`, booleans,
bounded integers, finite floats, and short strings; signed numeric literals also work.
Calls, named constants, arithmetic expressions, mutable containers, bytes, ellipsis, and
non-finite values do not produce literal-default facts. No `eval`, `exec`, import of indexed
modules, or evaluation of default expressions takes place.

For example, `def f(limit=60)` can produce a literal fact. `def f(limit=DEFAULT_LIMIT)` cannot,
even if another line assigns `DEFAULT_LIMIT = 60`. That would require a separately scoped
binding analysis. This applies to KT's existing `chunk_text` named-constant defaults too.
The parser does not compile the module or establish that it would execute successfully.

The whole declaration, including decorators and body, must fit in the cited original span.
A header alone cannot establish one of these facts. This conservative policy loses facts
for long functions, partially retrieved definitions, and many split class chunks. It avoids
claiming source coverage that retrieval did not actually provide. Missing catalogue entries
are insufficient evidence, never proof that a symbol or default does not exist.

AST end columns are UTF-8 byte offsets; stored offsets are Python character positions.
The extractor converts byte columns before taking original-source slices. It preserves
Unicode, BOM, LF, and CRLF. Bare-CR files are explicitly unavailable in this slice to avoid
inconsistent line coordinates with existing source references.

## Bounds and failures

- Per Python file: 200,000 UTF-8 bytes, 10,000 AST nodes, 256 direct definitions,
  and at most eight nested class levels. Over-budget or unparseable files yield no catalogue.
- Per request: at most 32 source chunks and eight parsed Python documents. At most 32
  catalogue entries are admitted; over-budget catalogues return HTTP 503 before generation.
- Catalogue JSON has a separate maximum of 12,288 UTF-8 bytes, checked before model calls.
  This bounds added prompt data; exact full-prompt generation-token budgeting remains open.
- Names/parameters over 128 characters and strings over 160 characters are omitted. Integers
  above 128 bits and rendered fact texts above 1,200 characters are omitted. Values are never
  silently shortened into different assertions. Markdown code fences quote rendered values.
- Full-file content hashes and scoped source identity are checked again when attaching facts.
  Source integrity failures produce the existing explicit provenance error path.

The existing `VERIFICATION_ENABLED` flag controls this capability and stays **false** by
default. Word chunking remains the publication default. Both word and AST policy paths are
tested. Enabled verification still prepares the configured NLI provider before generation,
even for a request whose final claims are entirely static facts. Those facts never use its
scores. Free-form `code_behavior` and prose claims about source-code chunks remain unresolved.

## Validation and the real example

Unit tests cover Unicode/BOM/CRLF spans, decorated async methods, positional/keyword defaults,
duplicate names, conditional/local definitions, unexecuted side effects, computed defaults,
partial definitions, changed IDs, malformed claims, code-claim bypasses, and budgets. Real
SQLite repository/API tests exercise both policies, current versus historical evidence,
workspace/KB boundaries, forged source references, and explicit capacity failures. These are
not PostgreSQL deployment tests.

The [initial source-fact smoke](results/2026-12-20-source-facts-smoke-initial.json) captures committed
`ai/retrieval.py` from revision `efb1637`, publishes it to isolated SQLite/in-memory vectors
with the real pinned Nomic embedder, retrieves through the live hybrid path, and builds the
source catalogue. Eight deterministic contract challenges check a valid selection, invented
ID, extra assertion, wrong citation, behavior claim, prose-on-code claim, uncatalogued chunk,
and changed commit. These are functional checks, not a held-out quality benchmark.

All eight contract challenges passed. In the first generation run, Qwen selected the correct
literal-default ID but omitted the required `kind` field. The strict parser returned `invalid_output` and
abstained, so the functional generation acceptance check failed. This initial failure is
preserved in implementation commit `bec890c`. The follow-up gives generation one explicit
output contract and complete copyable claim objects in the catalogue. It retains the strict
required `kind` field and a regression guard for the observed failure.

The [single-schema rerun](results/2026-12-20-source-facts-smoke-single-schema.json) passes generation acceptance and
all eight contract checks on the same captured revision, source, question, expected fact,
Nomic digest, and Qwen digest. It selects `rank_constant=60` in the declaration at lines
24-46. Publication takes 3,549.62 ms, live retrieval including catalogue construction
115.95 ms, and source lookup 7.35 ms. Generation plus verification takes **108.83 seconds**
on CPU, versus 115.45 seconds in the initial run. These are individual functional timings,
not a latency comparison or distribution; the prompts differ and cache state is uncontrolled.
The successful copy does not establish model reliability or justify default enablement.

The same runner optionally asks the real local Qwen model to select the literal-default
fact for `reciprocal_rank_fusion.rank_constant`. Inspect the saved acceptance flag, exact
selected fact, model digest, original source, raw model output, and timings. This single
question cannot establish relevance, recall, or generated-answer quality. No reserved
developer retrieval questions run, and no application DB/vector state is modified.

The [initial prose regression](results/2026-12-20-source-facts-prose-regression-initial.json) separately
checks the revised prompt through real generation/NLI on a stated retry limit and an uncovered
backup policy. It catches another availability error: with no catalogue, the model invents
a fact ID for the supported prose claim, which is rejected; the uncovered question still
abstains. That prompt experiment is preserved in commit `740bddd`.

The final prompt exposes source-fact variants only when a catalogue exists. Without one,
it offers the prose/behavior contract alone; validation still rejects invented IDs and
missing required fields. The [final prose regression](results/2026-12-20-source-facts-prose-regression.json)
passes both acceptance checks: it returns the stated five-attempt limit through real NLI
and abstains on the uncovered backup policy. The
[final source run](results/2026-12-20-source-facts-smoke.json) passes the same source question
and all eight contract checks with this final implementation. It records 4040.74 ms
publication, 89.76 ms retrieval/catalogue construction, 5.64 ms source lookup, and
102.36 seconds generation/verification. Both final reports match the final measured code.
These examples remain development smoke checks, not
independent evaluation or evidence for enabling the feature by default.
Full automated validation remains 322 passing tests, Ruff, and mypy over 127 source files.

```powershell
uv run python -m evals.snapshot_smoke --revision efb1637 `
  --include ai/retrieval.py --chunking-policy git-python-ast450-v1 `
  --source-facts --generate `
  --question 'What literal default does reciprocal_rank_fusion declare for rank_constant? Select only that source fact.' `
  --expect-source-symbol reciprocal_rank_fusion --expect-source-parameter rank_constant `
  --output source-facts-smoke.json
uv run pytest -q
uv run ruff check .
uv run mypy .
```

Prepare the generation/embedding models and local verification assets as in Lesson 10.
`--generate` requires `--source-facts`; ordinary snapshot smoke runs still skip generation.
Implementation/model identities are checked across the run. The report's timings describe
one smoke with local models, not p50/p95 load behavior. The application PostgreSQL migration
is still awaiting valid local credentials; this change adds no database migration.

## Teach-back and remaining work

Explain why the fact must be generated by the server, why a matching symbol name alone
cannot validate arbitrary prose, and why an old fact ID must fail after a revision change.
Compare a literal default with a named constant and a function call default. Explain why a
missing fact cannot support a negative claim and why decorators/rebinding prevent a runtime
interpretation. Locate the exact original bytes behind an accepted source fact.

Still open: independently reviewed real claim labels, compound and multi-source claims,
constant/import/reference resolution, source-level behavior checks, isolated execution
checks, durable claim assessments, and complete-answer quality/load evaluation. Parsing
source is not a substitute for these. Next performance slice: bounded embedding caching
and stage timing, which address another of Patric's explicit requests without promoting
these experimental verification defaults.

Primary reference: [Python 3.12 AST documentation](https://docs.python.org/3.12/library/ast.html)
describes function argument/default structure and UTF-8 byte column offsets.
