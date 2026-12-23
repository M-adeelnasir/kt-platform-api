# Lesson 15 — Cross-file Python imports and candidate references

Implemented: 2026-12-20. A bounded first slice of cross-file discovery in milestones 9/10.

This lesson records server version 1.1.0 and four tools. The subsequent
[Lesson 16](16-bounded-code-search.md) adds code search in version 1.2.0; this lesson's
earlier report retains its measured implementation and contract identities.

KT can now connect an exact current Python definition to explicit imports and matching
name expressions in another file of the same repository snapshot. Each match carries
original commit/blob/path/line/character evidence and a backing source-chunk UUID. The
lookup performs syntax analysis without importing, evaluating, or executing repository code.

## The engineering decision

An import statement is observable syntax. A name expression beside an import is a useful
candidate, but it does not establish a runtime binding: shadowing, import hooks, mutation,
and control flow can change its meaning. This distinction shapes the public contract.
All results have `complete: false`; every load has `association: candidate_only`.

The operator supplies one repository `source_id`, the exact definition `path`, and the
qualified `name`. `module_root` explicitly maps repository paths to dotted module names:
with root `src`, `src/pkg/target.py` maps to `pkg.target`. The default root is the repository
root. The implementation never guesses the host's Python path or imports a module to resolve it.

An existing positive definition lookup first anchors the target. A bounded scoped SQL read
then selects current Python chunks for that source. Their original source and provenance
are checked before parsing. A changed/missing second-read view fails instead of mixing
target and reference revisions. Reads describe the current view observed during the request;
publication can advance after it returns, so future uses must check freshness again.

## What is followed

| Source syntax | Candidate expression for `pkg.target.work` |
| --- | --- |
| `from pkg.target import work as run` | `run` |
| `import pkg.target as t` | `t.work` |
| `import pkg.target` | `pkg.target.work` |
| `from pkg import target as t` | `t.work` |
| `from .target import work` inside `pkg` | `work` |
| Definition in its own module | Exact local name expression |

Relative imports use the importing file's package/module coordinates, including package
`__init__.py`. Qualified definitions such as `Client.fetch` can produce a candidate for
`C.fetch` after a direct `Client as C` import; this is still attribute syntax, not method
dispatch resolution. Only direct module-body imports establish associations. Comments,
strings, stores, conditional/local imports, star expansion, re-export chains, dynamic
imports, instance attributes, and arbitrary transitive dependency paths are not resolved.

The analyzer flags possible shadowing when names occur in other counted bindings, and
flags selected dynamic constructs conservatively. This is a whole-file heuristic, not
scope/control-flow analysis; it can overflag and does not detect every rebinding. Absence
of a warning never promotes a load into a resolved reference. Even unshadowed imports
describe source spelling under the chosen module layout, not runtime import success.

## Interface and limits

`GET /knowledge-bases/{kb_id}/references` requires `name`, `path`, and `source_id`, with
optional `module_root`. It returns `kt-python-references-v1`, the target definition,
`status: ok | target_not_found`, file counts, skipped paths, uncovered span count, and matches.
Each match distinguishes `import_syntax` from `candidate_only` and includes its reason.
The configured KB remains outside MCP tool inputs; `source_id` is checked within that KB.

The stdio MCP server is now version `1.1.0`, adding `kt_find_references_v1(target)` to the
three existing tools. Existing tool contract versions remain unchanged. The shared async
client checks target identity and consistent result revisions; the HTTP CLI adds
`find-references` using the same API. Existing GET-only, timeout, redirect, and response-byte
boundaries remain in force.

```powershell
uv sync --extra verification --extra rerank --extra agents
uv run --no-sync python -m scripts.code_discovery --kb-id YOUR-KB-UUID find-references work --path src/pkg/target.py --source-id YOUR-SOURCE-UUID --module-root src
```

> These are the original limits. [Developer tooling](../operations/developer-tooling.md#reference-lookup-limits)
> describes the current ones.

The engine admits at most 32 nonempty Python documents, 256 chunks, 512 KiB of total source,
200,000 UTF-8 bytes and 10,000 AST nodes per file, 64 matches, 1,024 characters per import/
load span, and 64 KiB of result JSON. Capacity overflow returns 503 rather than silently
truncating. The initial definition lookup also retains its existing stricter candidate limits.
These are request-local materialization/parser/output budgets, not SQL execution deadlines.

Unparseable files, unsupported ASCII module paths, and files outside the selected module
root are listed as skipped. A reference not wholly covered by a verified chunk increments
`uncovered_spans`. Only documents with indexed chunks are scanned. Ambiguous module paths
among scanned documents fail explicitly. Empty/unindexed files, missing allowlist content,
unsupported syntax, and other omitted forms keep coverage incomplete even when counters
are zero. AST-policy publication already rejects invalid Python before discovery.

AST columns are UTF-8 byte offsets while stored source spans count Python characters.
The analyzer converts columns against original lines, retaining BOM/CRLF and non-ASCII
text. Each returned spelling must equal its exact original span; source retrieval remains
available for independent inspection through its chunk UUID.

## Recorded evidence

The [real smoke](results/2026-12-20-python-references-smoke.json) captures `ai/retrieval.py`
and `evals/harness.py` at `34b3a4c`, publishes ten AST chunks using actual Nomic embeddings
to isolated storage, and exercises the real API plus official MCP SDK. It finds
`retrieve_candidates` imported at `evals/harness.py:24` and used at line 82. API and MCP
results agree; both original spans and revision identities match fetched current source.
Two files are checked, with zero skipped files and zero uncovered candidate spans.

Publication takes 5,179.90 ms, retrieval takes 70.38 ms, and the complete reference smoke
takes 314.31 ms, including direct/MCP lookups and evidence reads. These single observations
are functional diagnostics, not p50/p95, a speed comparison, reference recall measurements,
or an autonomous agent evaluation. No answer generation or production DB/vector writes occur.

```powershell
uv run --no-sync python -m evals.snapshot_smoke --revision 34b3a4c --include ai/retrieval.py --include evals/harness.py --chunking-policy git-python-ast450-v1 --question retrieve_candidates --references-symbol retrieve_candidates --references-path ai/retrieval.py --expect-reference-path evals/harness.py --output docs/engineering/results/2026-12-20-python-references-smoke.json
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:9'
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync mypy .
```

Validation: 418 tests, Ruff, and mypy for 148 source files pass. New cases cover aliases,
relative packages, Unicode coordinates, shadowing/dynamic warnings, unsupported forms,
both chunk policies, source retirement, scope isolation, changed snapshot views, source
tampering, module collisions, result limits, typed-response rejection, and API/CLI/MCP parity.

## Teach-back and remaining work

Find one definition's import and load in another file, fetch both source chunks, and
explain why their verified text establishes less than runtime resolution. Rebind the alias
in a local exercise and predict the warning. Explain why changing `module_root` changes
the module interpretation without changing original evidence. Diagnose an unresolved
reference caused by a re-export, instance access, or unsupported conditional import.

The [updated playbook](playbooks/python-symbol-investigation.md) incorporates candidate
references. Code search, durable indexes, scope-aware binding analysis, multi-hop traversal,
independent reference labels/recall, a real IDE/LLM agent evaluation, teach-back, PostgreSQL
integration, authentication, statement deadlines, and load tests remain open. The retrieval
roadmap also retains ANN/quantization, freshness, and human evaluation gates. See
[ADR 0012](decisions/0012-python-import-reference-candidates.md).

Primary references: [Python 3.12 AST coordinates and nodes](https://docs.python.org/3.12/library/ast.html)
and [Python import machinery](https://docs.python.org/3.12/reference/import.html).
