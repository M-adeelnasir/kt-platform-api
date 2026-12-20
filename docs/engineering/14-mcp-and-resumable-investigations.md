# Lesson 14 — MCP tools and bounded, resumable investigations

Implemented: 2026-12-20. First protocol/workflow slices of milestones 10 and 11.

This lesson records server version 1.0.0 and its three initial tools. The subsequent
[Lesson 15](15-python-import-reference-discovery.md) adds a fourth reference tool in
version 1.1.0; the original smoke and contract versions retain their historical identities.

A client can now discover three read-only MCP tools and resolve one exact Python definition
through the existing scoped API. The same deterministic workflow can save a local checkpoint
and resume by reading current evidence again. No model chooses tools, generates a plan, or
executes retrieved code in this implementation.

## Contracts and boundaries

The optional `agents` extra pins the official Python SDK to `mcp==2.4.0`. The stdio server is
`kt-code-tools`, version `1.0.0`. It exposes these typed tools:

| Tool | Input | Result |
| --- | --- | --- |
| `kt_find_symbol_v1` | Exact ASCII qualified `name`, optional repository-relative `path` and `source_id` | `kt-code-tools-v1` envelope around incomplete current-definition results |
| `kt_get_source_v1` | `chunk_id` UUID | Same envelope around exact original source, provenance, and `is_current` |
| `kt_investigate_symbol_v1` | `target` containing the definition lookup inputs | `kt-investigation-v1` state with attempts, status, matches, and checked evidence |

The operator chooses the API URL and KB at process startup. Tool arguments cannot select a
different host or KB. The shared async client issues only fixed-route GET requests, rejects
redirects, validates typed responses, and does not echo backend error bodies. Source is
untrusted data, including comments that look like instructions. Read-only MCP annotations
are descriptive hints; the fixed GET-only implementation supplies the actual restriction.

Backend workspace/KB scoping is inherited. The seeded-member application identity remains
an MVP limitation: this server does not introduce external authentication, user delegation,
or a shared-deployment authorization system. URL validation is not a network allowlist;
the operator must choose the intended API endpoint.

## Deterministic state machine

The workflow calls `find_symbol`, then fetches source only when exactly one match exists.
It checks chunk identity, repository, commit, blob, path, content identity, chunk policy,
current status, character containment, and line alignment. Only then is status `complete`.
The trusted API remains responsible for validating the complete original file: a partial
source excerpt cannot independently establish a full-file hash.

Zero matches produces `not_found`; multiple matches produces `ambiguous`. Both require
careful interpretation because `complete_search` is always false. A completed workflow
establishes a positive syntax location, not runtime behavior, absence elsewhere, or a
complete answer to an arbitrary developer question.

| Bound | Default and behavior |
| --- | --- |
| Tool calls | Six across the checkpoint lifetime; explicitly configurable from two to twelve in typed state |
| Retries | At most two attempts per logical step, only for declared transient failures; 50 ms backoff |
| HTTP request | Ten-second total async deadline, including streamed response consumption |
| Workflow invocation | Thirty seconds, configurable up to 120; a new deadline starts on resume |
| Response/checkpoint | 128 KiB of decoded HTTP response, typed tool payload, or checkpoint JSON |
| Accepted evidence | At most 32 KiB of UTF-8 source in a completed investigation |

The MCP SDK may represent a result as both text and structured content; the typed payload
limit is not an exact serialized MCP wire-message limit. Existing API candidate and parser
bounds still apply. These are client/workflow budgets, not SQL statement deadlines,
distributed quotas, or limits on how many new workflows an operator can start.

Cancellation propagates through the async MCP/client call. The workflow clears evidence,
records cancelled status, and re-raises cancellation. An explicit cancellation event is
checked between calls/retries. Already-running backend thread/SQL work is not guaranteed
to terminate when its caller stops awaiting it.

## Run and resume

Install the extra, start the usual API with a published repository snapshot, and substitute
the intended KB UUID. The MCP process uses stdout for protocol traffic:

```powershell
uv sync --extra verification --extra rerank --extra agents
uv run --no-sync python -m scripts.mcp_code_tools --kb-id YOUR-KB-UUID
```

An MCP host should launch that module using the repository as its working directory and
the configured Python environment. No specific IDE/host configuration is changed here.
For an explicit local checkpoint, use the separate investigation CLI:

```powershell
New-Item -ItemType Directory -Force .investigations
uv run --no-sync python -m scripts.investigate_symbol --kb-id YOUR-KB-UUID --name reciprocal_rank_fusion --state .investigations/rrf.json
uv run --no-sync python -m scripts.investigate_symbol --kb-id YOUR-KB-UUID --resume --state .investigations/rrf.json
```

Exit codes are 0 for completion, 1 for an unresolved workflow, 2 for a configuration or
checkpoint error, and 130 for an interrupted CLI. A new run refuses an existing checkpoint.
Resume requires the same API/KB binding, clears saved evidence, and performs fresh reads;
prior attempts still consume the lifetime call budget. It may resolve a newer current
revision, which is recorded in the new evidence instead of silently reusing old proof.

Checkpoint writes replace a sibling temporary file and assume one writer. They can contain
source code and are neither signed nor a durable job queue. `.investigations/` is ignored
by Git; choose local access controls and storage appropriate to the source. MCP tools have
no checkpoint-path argument and never write these files themselves.

## Evidence and reproduction

The [recorded smoke](results/2026-12-20-mcp-investigation-smoke.json) captures `ai/retrieval.py`
at `87a142f`, publishes actual Nomic embeddings to isolated storage, and exercises the
official SDK against the real FastAPI application through ASGI transport. Discovery,
versioned structured results, source identity, a two-call investigation, a four-call
resumed state, and a three-call deliberately transient-failure scenario all pass.

The plain two-read path takes 66.89 ms and the MCP investigation takes 27.29 ms in this one
serial example. The plain path runs first and warms request-local/system state; these are
functional smoke timings, not a controlled comparison or evidence that MCP improves speed.
There is no production DB/vector write, answer generation, or LLM/IDE agent evaluation.

```powershell
uv run --no-sync python -m evals.snapshot_smoke --revision 87a142f --include ai/retrieval.py --chunking-policy git-python-ast450-v1 --question reciprocal_rank_fusion --mcp-symbol reciprocal_rank_fusion --output docs/engineering/results/2026-12-20-mcp-investigation-smoke.json
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:9'
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync mypy .
```

Tests additionally launch a real stdio SDK subprocess for discovery, cancel an actual SDK
tool call, exercise the isolated repository publication/API/MCP path, reject malformed or
oversized responses, withhold stale/mismatched evidence, and check retry/deadline/call-budget
behavior. CLI tests confirm resume refetches stale evidence and new runs preserve existing
checkpoints. Validation: 382 tests, Ruff, and mypy for 143 source files.

## Teach-back and remaining work

Use the [investigation playbook](playbooks/python-symbol-investigation.md) to investigate
one definition. Explain which fields bind its fact to source and why a historical result
can be inspectable without being valid as current evidence. Predict the ledger after one
failed lookup, a retry, a source fetch, and a resume; then confirm it from the checkpoint.
Cancel a call, inspect its trace, and explain what backend work might still be running.

Cross-file imports/references, `search_code`, history discovery, an actual coding-agent/IDE
demo, task-quality evaluation against simpler direct calls, PostgreSQL service validation,
real identity, and load/deadline gates remain open. Independent labels, larger evaluations,
and Adeel's teach-back remain separate completion gates. See
[ADR 0011](decisions/0011-mcp-and-bounded-investigations.md).

Primary references: [official Python SDK](https://github.com/modelcontextprotocol/python-sdk),
[SDK tools](https://py.sdk.modelcontextprotocol.io/servers/tools/),
[SDK testing](https://py.sdk.modelcontextprotocol.io/get-started/testing/), and
[MCP tool specification](https://modelcontextprotocol.io/specification/2026-07-28/server/tools).
