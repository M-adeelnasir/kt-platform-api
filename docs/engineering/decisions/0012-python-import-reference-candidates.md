# ADR 0012 — One-hop import syntax and candidate references

Date: 2026-12-20. Status: accepted for local development; resolution/scale/deployment gates open.

## Decision

Extend the existing positive-definition tools with a bounded request-local Python reference
lookup. Require an exact definition name/path and repository source ID within the configured
KB. Make module-root interpretation explicit. Scan only that source's current snapshot and
validate all participating chunk/file identities before returning revision-linked spans.

Expose direct import syntax and matching load expressions under `kt-python-references-v1`
through the API, GET-only CLI, and `kt_find_references_v1` on MCP server version `1.1.0`.
Every load remains a candidate; every result marks coverage incomplete. Conservative
shadowing/dynamic warnings are diagnostics, never an assertion of resolved bindings.

## Rationale and alternatives

The existing source/provenance path supplies a useful small cross-file slice without
executing repository modules or introducing a language-server dependency. Explicit source
selection prevents unrelated repositories/revisions from forming one graph. Original
spelling, source coordinates, and chunk IDs make associations inspectable.

Text search alone admits comments and unrelated identifiers. Runtime imports can execute
untrusted code and depend on the host environment. A full static type/binding engine could
improve resolution and coverage, but needs its own environment, scope semantics, budgets,
and evaluation. Start with inspectable syntax associations and preserve those distinctions.

## Evidence and costs

The [pinned KT smoke](../results/2026-12-20-python-references-smoke.json) checks two source
files and ten real embedded chunks at `34b3a4c`. It finds one import and one candidate load
of `retrieve_candidates` in `evals/harness.py`, with exact source evidence and API/MCP parity.
The full reference section takes 314.31 ms once; this is neither a load nor quality study.
Separate tests verify actual API/CLI/MCP parity and source/scoping/resource failures.
418 tests, Ruff, and mypy (148 source files) pass locally with AI services unavailable.

Each request scans/revalidates bounded source again: at most 32 nonempty Python files,
256 chunks, 512 KiB total source, per-file parser caps, and 64 returned matches within
64 KiB of JSON. Overflow fails explicitly. This sacrifices scale for a transparent first
implementation and does not set database statement deadlines or a global concurrency quota.

## Consequences and follow-up

Load candidates can be wrong or missing. Relative/root interpretation is static; import
hooks, rebinding, instance dispatch, re-exports, conditional/local imports, star expansion,
and transitive paths are not resolved. Skipped files and uncovered spans remain visible;
zero counters never establish completeness. Current reads can become historical later.
Full-file integrity remains the backend's responsibility, and actual identity is still an
application deployment gate.

Keep this path deterministic. Before promoting stronger reference claims or adding graph
traversal, collect independent labels and compare scope-aware analysis against this baseline
for precision, coverage, budgets, and failure behavior. A real coding-agent demo, service
integration/load tests, and Adeel's teach-back remain required. See
[Lesson 15](../15-python-import-reference-discovery.md) for reproduction and limitations.
