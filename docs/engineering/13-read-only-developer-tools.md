# Lesson 13 — Read-only symbol/source tools and repeatable checks

Implemented: 2026-12-20. First slices of milestones 9, 10, and 12; their full gates remain open.

The source-fact extractor can now serve a deterministic developer query directly. An API
and HTTP CLI find a positive Python definition at an explicit source revision and retrieve
its original evidence. This path performs no embedding, generation, NLI, or source execution.
A Windows/Linux workflow also makes the existing quality checks repeatable on future changes.

## The API contract

```text
GET /knowledge-bases/{kb_id}/symbols?name=Client.fetch
GET /knowledge-bases/{kb_id}/symbols?name=Client.fetch&path=src/client.py&source_id={uuid}
GET /knowledge-bases/{kb_id}/sources/chunks/{chunk_id}
```

`name` is an exact ASCII Python qualified name, at most 128 characters. Names are case
sensitive at AST matching time. The optional `path` is an exact repository-relative Python
path; `source_id` narrows the source. Literal inputs are parameterized in SQL. Calls first
require a KB in the caller's workspace, then use the existing scoped/current evidence joins.

The symbol response contains:

- `mode: "current_direct_python_syntax"` and the requested name.
- `candidate_chunks_checked`, bounded to 32.
- `matches`: server-derived definition facts, each with an exact commit/blob/path/line/
  character range and a backing `chunk_id`.
- **`complete: false`**. This deliberately restricted lookup never establishes exhaustive
  symbol coverage or proves that a missing name does not exist.

The source endpoint returns original text with its reference and `is_current` flag. Symbol
lookup uses current ready snapshots; explicit source fetch can still resolve historical
ready chunks within the same workspace/KB. A caller can therefore inspect the exact evidence
behind an older citation without mistaking it for current source.

## Selection, bounds, and limitations

SQL selects current Python snapshot chunks containing the last qualified-name component.
That substring prefilter only forms candidates. The existing bounded Python parser verifies
the exact qualified definition and original source span. String/comment mentions are not
definition evidence. Facts are deduplicated across overlapping chunks using exact source
identity/range, rather than returning duplicate occurrences for one definition.

Lookup inherits the source-fact parser's restrictions: direct module/class definitions,
duplicate qualified names omitted, whole definitions inside cited chunks, Python 3.12,
200 KB/10,000 nodes/256 definitions and bounded nesting per file. It omits conditional and
local definitions, incomplete/long definitions split across children, unsupported syntax,
and bare-CR source. ASCII-only query identifiers are another explicit first-version limit.
No binding/import/reference resolution, inheritance analysis, dynamic dispatch, or runtime
behavior is inferred. This is a request-local syntax index, not a persistent language server.

Candidate overflow above 32 chunks or eight Python documents produces HTTP 503. Symbol
JSON is capped at 65,536 UTF-8 bytes; oversized output also fails explicitly. Callers should
narrow source/path filters. These bounds cover materialized candidates, parsing, and output;
they do not bound database scan time. SQL statement deadlines, indexes, scale testing, and
pagination remain operational/interface gates. No truncated list is labeled exhaustive.

Bad names/paths produce 422, an inaccessible KB produces 404, and integrity/capacity failures
produce 503. An empty successful result still has `complete: false`. Existing workspace/KB
scoping is preserved; the application's seeded-member MVP is still not external identity
verification, so shared deployment remains gated on actual authentication/authorization.

## A CLI an agent can call

```powershell
uv run python -m scripts.code_discovery --kb-id <kb-uuid> find-symbol Client.fetch
uv run python -m scripts.code_discovery --kb-id <kb-uuid> find-symbol Client.fetch --path src/client.py
uv run python -m scripts.code_discovery --kb-id <kb-uuid> get-source <chunk-uuid>
```

The default server is `http://localhost:8000`; `--base-url` can select an explicit server.
The CLI issues GET requests, validates typed responses, caps response data at 128 KiB, uses
10-second HTTP client timeouts, and prints JSON. It follows no redirects. Failure output
contains status or generic error categories without server-body details. HTTP timeouts are
per network phase, not a hard whole-operation deadline. A successful empty lookup exits zero;
callers must inspect matches and completeness.

This is an HTTP CLI integration boundary. An MCP server, an IDE integration, a coding-agent
tool-use evaluation, pagination/cancellation contracts, and investigation orchestration have
not been implemented by this slice.

## Validation and measured example

All **358 tests** pass with the model base URL set to an unused local port, including the
new API and CLI tests. Mypy passes for **136 source files** and Ruff passes. New cases cover
both chunk policies, current versus retired definitions, exact source/path filters, wrong
KB/source queries, literal input validation, duplicate/conditional omissions, explicit
capacity failures, changed source integrity, bounded CLI responses, and sanitized failures.

The [real smoke](results/2026-12-20-code-discovery-smoke.json) captures committed
`ai/retrieval.py` at `632356b`, publishes it to isolated SQLite/in-memory vectors with real
Nomic embeddings, then looks up `reciprocal_rank_fusion`. It exercises the actual FastAPI
endpoint and CLI through an in-process TestClient. CLI symbol output matches API output,
source fetch resolves current original text, and every match has the captured commit.
The recorded combined API/CLI portion takes **171.60 ms** for this one example. This is
functional evidence, not a network/server-load or search-quality benchmark.

```powershell
uv run python -m evals.snapshot_smoke --revision 632356b --include ai/retrieval.py `
  --chunking-policy git-python-ast450-v1 --symbol reciprocal_rank_fusion `
  --output code-discovery-smoke.json
```

The report includes the real Git/model identities, original evidence, API/CLI outputs,
implementation hash, and stage timings. It generates no answer and makes no application
DB or persistent vector writes. Reserved developer test questions remain untouched.

## Continuous checks

[The workflow](../../.github/workflows/quality.yml) runs on pull requests, main/codex branch
pushes, and manual dispatch, across Ubuntu and Windows with Python 3.12. It uses pinned action
commits, uv 0.10.2, frozen dependency installation including optional inference runtimes,
lock consistency, Ruff, mypy, and pytest. Subsequent commands use `--no-sync` to keep that
installed environment intact. It does not need local model weights or application services.

Permissions are limited to repository contents read; checkout credentials are not persisted.
The jobs have a 20-minute limit and cancel superseded runs. No deployment, publishing,
artifact upload, production credentials, or message sending is configured. The equivalent
local tests passed with AI services unavailable. After pushing `87a142f`, both hosted
Windows/Linux jobs pass in
[run 50670290359](https://github.com/M-adeelnasir/kt-platform-api/actions/runs/50670290359).
Branch protection remains a separate repository setting and has not been changed.

Primary configuration references checked for this workflow:
[checkout](https://github.com/actions/checkout),
[uv's GitHub Actions guide](https://docs.astral.sh/uv/guides/integration/github/).

## Teach-back and next work

Explain candidate matching versus definition evidence, why `complete` stays false, and
which facts a code tool can establish without model inference. Trace a returned symbol to
its original chunk and historical/current status. Diagnose a 503 caused by broad filters.
Explain the API/CLI contract, how MCP adds protocol discovery, and why CI configuration
and an observed hosted CI result are separate evidence.

The subsequent [Lesson 14](14-mcp-and-resumable-investigations.md) adds versioned read-only
MCP contracts and a bounded investigation with retry/cancel/resume traces. Keep ANN/quantization,
full-load, source freshness/retention, actual identity, and real PostgreSQL/vector-backend
gates visible. Independent labels and teach-back exercises remain separate from code checks.
