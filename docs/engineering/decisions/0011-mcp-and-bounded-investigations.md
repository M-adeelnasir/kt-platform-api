# ADR 0011 — Official MCP contracts and a deterministic investigation

Date: 2026-12-20. Status: accepted for local development; shared deployment remains gated.

## Decision

Use the optional, pinned official `mcp==2.4.0` SDK to expose three stdio tools backed by
the existing API: exact Python definition discovery, exact source retrieval, and a bounded
definition investigation. Keep operator-selected API/KB scope outside tool inputs. Use
typed, versioned outputs and descriptive read-only annotations.

Implement orchestration as two deterministic logical steps, with a typed attempt ledger,
six-call default lifetime budget, transient-only bounded retries, a per-invocation deadline,
propagated cancellation, and explicit unresolved outcomes. Support explicit local CLI
checkpoints. On resume, discard old proof and refetch against the same configured scope.
Current checked evidence may come from a newer revision; the new reference states it.

## Why

The API/CLI slice already supplies scoped, bounded, provenance-bearing syntax evidence.
MCP adds discoverable machine contracts without duplicating parsing or publication. A
deterministic workflow makes attempts and failure behavior reviewable before introducing
model-driven routing. An unconstrained agent loop is unnecessary for this two-read task.

Avoid hand-written JSON-RPC or an internal MCP imitation: the official SDK supplies protocol
handling and supports real client/server interoperability tests. Keep the extra optional
for ordinary API users and install it explicitly in both hosted CI jobs.

## Validation and costs

The [isolated real Git/model/API/SDK smoke](../results/2026-12-20-mcp-investigation-smoke.json)
resolves one definition in two calls, refetches after a checkpoint in four cumulative calls,
and recovers from one injected transient failure in three calls. Recorded traces connect
the workflow, tools, API, and source checks. Real stdio discovery and SDK cancellation are
also tested. Local checks pass: 382 tests, Ruff, and mypy (143 source files).

The smoke's direct-read 66.89 ms and MCP-workflow 27.29 ms timings are single, order-dependent
functional observations. They establish no latency improvement, throughput, task-quality
gain, or LLM/IDE compatibility beyond the tested official client. SDK dependencies add
installation weight. API/workflow caps can explicitly reject large definitions/responses.

## Limits and follow-up

MCP annotation hints do not authorize callers. Fixed GET routes and configured scope supply
the read-only behavior; backend identity remains the seeded-member MVP. External identity,
delegation, statement deadlines, load validation, and production DB/vector tests are open.
Client cancellation cannot promise termination of backend work already running.

Checkpoint replacement assumes one writer. Files can contain source, are not signed, and
are not a durable queue or distributed quota. Refetching prevents saved source from being
treated as fresh proof, but a user can edit scheduling fields or start another workflow.
The API remains trusted for full-file content validation. Syntax/provenance checks do not
establish runtime behavior, exhaustive lookup, or semantic answer support.

Retain the simpler direct tools for callers that do not need orchestration. Before broadening
the workflow, evaluate cross-file questions, code search/references, and a real agent/IDE
demo with task success, failures, budgets, and comparison against direct calls. See
[Lesson 14](../14-mcp-and-resumable-investigations.md) for reproduction and teach-back.
