# ADR 0009 — Keep a scoped, bounded document embedding cache optional

Date: 2026-12-20. Status: implemented and measured; default enablement deferred.

## Decision

Share bounded document embedding batching between ordinary ingestion and snapshot
publication, and support a disabled-by-default process-local LRU. Scope exact input/model
identities by workspace, knowledge base, and source. Retain float64 vectors without raw
source strings. Preserve new-publication vector IDs/metadata even when the computation hits.

Require an explicit local model digest when enabling reuse, and check resolved identity
before and after each call, including all-hit calls. The operational precondition is a
stable model deployment; two inventory observations cannot atomically lock external tag
management. Model/index compatibility remains a separate requirement.

Use entry, payload-byte, and insertion-age limits, short map locks, and a global generation
fence on invalidation. Do not retain new values from a failed multi-batch service call.
Repository publication retains its outer embed/upsert blocks and existing activation rules.
Valid computation from earlier blocks may survive a later publication failure.

## Rationale and limits

Starting in process avoids introducing persistent tenant-sensitive cache storage or a
network/cache-availability dependency. The tradeoffs are per-worker duplication, local
invalidation only, opportunistic expiry, and no guaranteed distributed purge lifecycle.
Entry count bounds key/metadata overhead; the byte limit describes packed vector payload.
Single-flight coalescing, process-wide compute admission, whole-operation deadlines,
and shared-cache retention are deferred. Cache-disabled batching also requires regression
validation because it changes the ordinary ingestion request shape.

Add correlated, request-local stage traces with counters and failure classes, excluding
source/question text and exception messages. Parent totals include child operations;
the sums cannot be treated as mutually exclusive latency components.

## Evidence and remaining gates

All 346 tests, Ruff, and mypy over 133 files pass. The earlier execution block is resolved.
The [real serial experiment](../results/2026-12-20-embedding-cache.json) records ten requests
per variant on a warmed Nomic model. Disabled/empty/warm p50 is 2059.91/2564.69/168.54 ms;
p95 is 2336.67/2708.96/226.60 ms. Warm requests avoid inference while still verifying
artifact identity. Empty-cache overhead is material and must not be hidden.

Authored cases cover exact input/order preservation, scope/configuration changes, LRU/TTL/
payload limits, late failure, no private text in traces, identity changes on warm hits,
in-flight invalidation, nested/thread-local traces, ordinary ingestion, and cross-commit
publication. The controlled runner compares disabled/empty/warm cache requests on frozen
source inputs, reports p50/p95 and stage counts, and checks exact paired vector equality.
Every paired empty/warm request returns exactly equal vectors/order. The corpus contains
only two unique frozen file inputs, with two duplicates per request; retained packed
payload is 12,288 bytes. This establishes functional reuse and a small-workload timing
tradeoff, not production load readiness or cold model startup performance.

Promotion requires those checks, inspected measurements, and separate operational load,
identity/index, and distributed retention gates. See
[embedding cache](../12-embedding-cache-and-traces.md) for the concrete commands and limitations.
