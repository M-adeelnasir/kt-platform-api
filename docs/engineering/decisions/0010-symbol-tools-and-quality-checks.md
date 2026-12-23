# ADR 0010 — Expose bounded positive symbol evidence through API and CLI

Date: 2026-12-20. Status: implemented; wider discovery/agent and deployment gates remain open.

## Decision

Reuse the current, scoped, integrity-checked source-fact path for exact ASCII-qualified
Python definition lookup. SQL substring matches form candidates; exact AST matches and
whole-definition source coverage establish returned positive facts. API output always
sets `complete: false`. A missing match cannot prove absence. Source/path filters narrow
work, and capacity excess fails explicitly rather than claiming an exhaustive truncated list.

Expose `GET /knowledge-bases/{kb_id}/symbols` and reuse exact source fetch through a bounded
GET-only HTTP CLI. Return explicit commit/blob/path/line/character evidence. Omit runtime,
binding/reference, import, conditional/local-definition, and language-server claims. Keep
the existing actual-authentication gate for shared deployment.

Add pinned Windows/Linux CI quality configuration using Python 3.12 and the frozen lockfile,
including optional runtimes, without application services/model weights. This advances
milestone 12 alongside the first 9/10 tool slice. Both hosted Windows/Linux jobs pass
after pushing `87a142f` in
[run 50670290359](https://github.com/M-adeelnasir/kt-platform-api/actions/runs/50670290359).

## Validation

358 local tests pass with AI service URLs unavailable; Ruff and mypy (136 files) pass.
The [real Git/model/API/CLI smoke](../results/2026-12-20-code-discovery-smoke.json) finds
`reciprocal_rank_fusion` at captured commit `632356b` and resolves its exact original source.
It uses isolated storage and actual FastAPI/CLI execution through TestClient, with a
171.60 ms combined API/CLI stage on this example. No network-server, real PostgreSQL,
production vector, coding-agent, MCP, or quality/load result is claimed.

## Consequences

The query avoids model calls and provides inspectable source evidence. It sacrifices
coverage and large-repository scale: 32 candidate chunks, eight parsed files, parser limits,
and a 64 KiB response bound. SQL scan time is not bounded by the result limit. Statement
deadlines, persistent indexing, pagination, cancellation, Unicode query handling, imports,
references, multi-file investigation, actual auth, and service integration gates remain open.

See [developer tools](../13-read-only-developer-tools.md) for reproduction and the exact boundary.
