# Connector synchronization and source freshness

KT refreshes normalized source documents by `(source_id, external_id)`. An unchanged poll
updates its fetched timestamp without embedding again. Changed text replaces current chunks;
title/link/author changes update metadata without re-embedding. Explicit provider deletion
events retire current content. Source, workspace, and knowledge-base scope are checked before
publication. Repository snapshots continue to use their separate versioned publication path.

## Deploy the schema change

Migration `d3e4f5a6b7c8` adds source sync leases, document ingestion revisions/tombstones,
knowledge-base/artifact content revisions, and the vector-cleanup outbox. Existing rows start
at revision zero and remain readable until their next refresh.

Apply the migration to the intended configured database before starting the matching API and
workers. Coordinate the deployment with active ingestion/synthesis jobs and the usual backup
and rollback procedures:

```powershell
uv run --no-sync alembic upgrade head
```

The migration chain, legacy-row backfills, and concurrent lock behavior pass the
[isolated PostgreSQL gate](postgres-integration.md). Apply and verify migrations against the
intended application database and validate external providers before shared deployment.
Downgrading removes freshness visibility fields;
retained historical artifacts must not be re-exposed through older application code. Prefer
a forward fix or a coordinated application/data rollback over an unattended schema downgrade.

## Sync lifecycle

`POST /connectors/sources/{source_id}/sync` retains its existing job interface. Result fields
include `fetched`, `ingested`, `updated`, `unchanged`, `deleted`, `chunks`, `errors`,
`cleanup_pending`, and `skipped_busy`.

- `ingested` counts newly created documents; `updated` includes text and metadata refreshes.
- `chunks` counts newly published chunks, excluding unchanged and metadata-only documents.
- `deleted` counts newly retired documents. Repeated/unknown tombstones are no-ops.
- `cleanup_pending` observes pending retired-vector jobs across the workspace.
- `skipped_busy` means another unexpired source sync owns provider polling.

A source lease lasts fifteen minutes and is renewed as work progresses. Each document
transaction checks ownership while holding the source row lock. An expired lease can be
reclaimed; a worker that lost ownership cannot publish a later document or release its new
owner's lease. PostgreSQL integration tests exercise separate worker connections and real
row locks. Provider timeout guarantees and deployment load still need their own validation.

Document text, current chunks, retired-vector jobs, and the knowledge-base revision publish
in one SQL transaction. Vector upserts occur before SQL commit. Failed embedding/upsert leaves
the previously committed SQL view intact. The same document/revision retry reuses vector IDs.
Deletion clears stored current document text/metadata and removes current chunks while keeping
a tombstone and monotonically increasing ingestion revision. Restore uses a new revision, so
delayed cleanup cannot target an older revision's IDs after content returns.

No missing-item sweep runs after a bounded poll. Google Drive emits explicit events for the
bounded trash listing and refreshes successfully extracted empty files. Permanent removal,
permission loss, complete change-feed coverage, and deletion events for the other adapters
remain provider-specific follow-up work. Provider-level extraction skips and listing caps
are not proof of an exhaustive inventory. `last_synced_at` advances only after normalized
events complete without ingestion errors; it is not an authoritative remote-corpus watermark.

## Generated-content and cache behavior

Meaningful document changes advance `knowledge_bases.content_revision`; repository snapshot
activation does too. Current knowledge-item reads include only matching content revisions.
Older generated artifacts remain stored but disappear from current summaries, onboarding,
gap hints, and exports. Regenerate synthesis after source changes.

Synthesis captures its input revision and checks it under a knowledge-base revision lock
before publishing. Answers likewise check that source material did not change between
retrieval/generation and answer logging. A conflicting answer request returns the existing
temporary-unavailability response; retry it against current material. These checks cover
application-controlled source revisions, not undetected remote edits or world-level truth.

Changed/deleted documents invalidate the local source-scoped embedding cache and fence older
in-flight cache writes. Other processes retain their own bounded/TTL caches; content-addressed
keys prevent changed text from reusing the old entry. This is not a distributed purge or an
erasure policy for historical QA, audit records, or previously generated artifacts.

## Retired-vector cleanup

Outbox jobs become visible with SQL publication. Connector sync drains a bounded batch, and
the scheduled workspace poll also queues `jobs.cleanup_vectors` independently of connector
availability. The worker claims jobs with `SKIP LOCKED`, validates the workspace namespace,
and excludes IDs that still belong to SQL chunks before issuing an idempotent vector delete.
Only a successful transaction removes the job. Failures retain an attempt count and error
class, and less-attempted work is selected first so failed jobs do not starve new cleanup.

For an explicit bounded retry:

```powershell
uv run --no-sync python -m scripts.reconcile_vectors --workspace-id YOUR-WORKSPACE-UUID --limit 32
```

Each job contains at most 256 IDs; one invocation processes at most 128 jobs (default 32).
If the vector backend is unavailable, old vectors may remain, but current retrieval hydrates
against SQL and cannot use retired chunk rows. Stale vector candidates can still reduce
candidate coverage until cleanup succeeds. Monitor pending jobs, attempts, and error classes.

SQL and external vector writes are not a distributed transaction. An acknowledged vector
upsert followed by SQL rollback/crash can leave uncommitted vector IDs outside this retired-ID
outbox. Same-revision retry repairs matching IDs; complete abandoned-write reconciliation,
source/KB purge, cross-worker cache purge, and service load/deadline validation remain open.
The cleanup command processes recorded retirement jobs; it is not a full orphan-index scan.

## Validation

The lifecycle suite exercises create/repeat/update/metadata/delete/restore, empty content,
post-upsert failure rollback and retry, deferred cleanup recovery, namespace/workspace/KB
scope, live-vector protection, bounded/fair cleanup, cache invalidation, lease contention/
reclamation, stale answer/synthesis refusal, current synthesis publication, sync statistics,
last-success timestamps, and Google trash/empty-file events. AI and vector adapters are
controlled doubles; SQL queries, transactions, and service paths are real isolated code.
Windows/Linux CI runs the isolated regression suite and compiles PostgreSQL DDL; the dedicated
PostgreSQL job requires real migrations, concurrency checks, and connector lifecycle tests.
See the [database gate](postgres-integration.md) for commands, evidence, and scope.

```powershell
uv run --no-sync pytest -q -m "not postgres" tests/test_connector_lifecycle.py
uv run --no-sync ruff check .
uv run --no-sync mypy .
```

References: [Google Drive query filtering](https://developers.google.com/workspace/drive/api/guides/search-files)
and [SQLAlchemy lock modes](https://docs.sqlalchemy.org/en/20/core/selectable.html#sqlalchemy.sql.expression.GenerativeSelect.with_for_update).
