# ADR 0005 — Publish immutable repository snapshots through an active DB pointer

Date: 2026-12-19. Status: implemented and locally validated; application DB migration pending login correction.

## Decision

Import committed, explicitly allowlisted Git source through an administrative CLI. Persist
snapshot/file/child identity and exact source coordinates, index each snapshot in a separate
vector namespace, then atomically publish its ready state and active commit in the database.
Keep old DB evidence for historical citation resolution; clean up retired vector namespaces
independently. Do not execute source, mutate the checkout, or expose local-path ingestion
through the public API.

The source is a manual `repository_snapshot` feed, excluded from the connected OAuth poller.
The existing source cursor holds its active full commit. Snapshot rows retain the expected
prior head and embedding profile; nullable document/chunk provenance preserves legacy data.
The migration must run before this application's updated queries, including legacy requests.

## Why separate namespaces

Putting staged vectors in the live namespace would let them occupy top-k slots before their
DB rows become current. Filtering at hydration would prevent stale citations but could still
crowd out valid current evidence. Snapshot-specific namespaces avoid that interaction: live
dense retrieval searches only scoped ready snapshots selected by active DB pointers, plus
the existing legacy namespace. BM25, parent reads, and current interview/synthesis document
lists use the same current-revision predicate.

Same-source writers are serialized with a source row lock during indexing, followed by an
expected-head conditional update. A conflict stays staged until reviewed. The DB publication
does not share a transaction with vector storage. Successful write calls are recorded;
Pinecone read-readiness/LSN barriers are not implemented. Deployment consistency, concurrency,
resource budgets, and load remain rollout gates rather than claims established by SQLite.

## Identity, bounds, and recovery

Capture resolves the commit/tree, reads raw Git blobs, and records a deterministic manifest
digest. It excludes dirty/untracked files and applies path, UTF-8, object-type, byte/count,
and command-time limits. Known secret/local/generated names are excluded; the allowlist still
requires operator review because it is not a content-based secret scanner.

Stable UUIDs derive from source/commit/path and child coordinates. File hashes, standard Git
blob identities, source/repository ownership, derived UUIDs, line bounds, and original-span
normalization are checked before repository evidence reaches generation/source lookup.
These are functional consistency checks against trusted captured state, not commit signatures,
proof of authorship, a malicious-DB defense, or citation entailment.

Staged DB rows commit before vector writes. Failures leave current evidence selected and
the staged namespace unsearched; retry upserts the same IDs. Ready state and active commit
commit together. Retired vector cleanup runs under a source lock and can be retried if it
fails; `cleanup_pending` describes that separate outcome. Source history remains available
through the scoped source endpoint with `is_current: false`.

`--restore` deliberately reactivates a ready historical snapshot. `--rebase-staged` accepts
the current active-head precondition after review without modifying the chosen Git commit.
Neither is an automatic response to a conflicting publication. Empty publication also needs
an explicit option. Repeated publication must reuse the source ID returned by the first run.

Defaults cap capture at 256 files / 200 KB each / 4 MB selected text and tree output, with
15 seconds per Git command. Indexing uses 32-child batches, at most 4096 children, and a
16,384-byte child limit. Dense search caps active sources at eight and rejects differing
snapshot profile strings. The CLI guards its model digest after each batch; legacy index
compatibility still requires an explicit embedding/index migration when models change.

## Validation evidence

- 241 tests pass, repository-wide Ruff passes, and mypy passes for 110 source files.
- Temporary real Git repositories test committed-vs-dirty content, allowlists, special
  objects, UTF-8/CRLF, capture budgets, and supported object-format interoperability.
- Real SQLAlchemy/FastAPI tests with model/vector doubles cover publication, original-source
  citations, history, update/delete/rename transitions, retries, failed cleanup, explicit
  restore/conflicts, malformed vectors/coordinates/reference metadata, and scope boundaries.
- The new Alembic revision executes upgrade/downgrade against representative SQLite legacy
  tables without losing their rows; PostgreSQL upgrade/downgrade DDL is also compiled.
- The [real-model smoke report](../results/2026-12-19-snapshot-smoke.json) captures
  `ai/chunking.py` at `024e6835a1d07d2ff63a3dd539155a03cba8f8e3`, publishes one child in
  isolated SQLite/in-memory storage, exercises live hybrid retrieval with Nomic, and resolves
  its original lines 1–53 and blob `1b56b2b3f5a87ec98499a03275b6fab2cac8d6ac`.

The smoke is a functional trace with one passage, no answer generation, no quality benchmark,
and no production DB/vector writes. Its implementation hash binds the measured code and
lockfile, while the source commit separately identifies the version that was indexed.

## Limits and next dependency

The configured local PostgreSQL connection rejects authentication; this migration has not
been applied there. Correct the local connection and run `uv run alembic upgrade head` before
using the updated API. PostgreSQL migration execution and concurrent-writer behavior are not
yet verified. The current authentication layer still resolves a seeded local member; these
scope tests are not a replacement for real identity/authorization before shared deployment.

This is full-snapshot replacement, not incremental embedding reuse. Unchanged files are
re-embedded per commit; abandoned-stage GC, history retention, background reconciliation,
vector readiness, and load testing remain open. Other connectors' update-skip behavior and
already generated artifacts/interview transcripts do not acquire revision lineage here.
Complete system-wide freshness requires tracking and invalidating those derived records.

The next code slice can now build Python AST-aware children/parents while preserving original
source coordinates. Claim verification, generation-token budgeting, broader relevance labels,
and deployment performance remain separate gates. See [source provenance](../08-versioned-source-provenance.md).
