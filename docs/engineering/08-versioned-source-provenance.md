# Lesson 8 — Versioned source evidence and safe publication

Milestone 6, repository snapshot slice. Updated: 2026-12-19.

A citation should resolve to the source used for an answer even after a file changes or is
deleted. KT now captures allowlisted committed Git blobs, publishes a versioned retrieval
index, and returns commit/blob/path/line references with repository citations. Historical
source lookup remains explicit; normal retrieval selects the source's published revision.

This establishes source identity and traceability. It does not prove that a generated claim
follows from its citation; semantic entailment and code-behavior checks remain separate work.

## The data path

```mermaid
flowchart LR
    G[Allowlisted committed Git objects] --> M[Bounded hashed manifest]
    M --> S[Durable staging: snapshot, files, children, offsets]
    S --> V[Isolated vector namespace per snapshot]
    V --> P[Ready state + active commit committed together]
    P --> R[Legacy namespace + current snapshot search]
    R --> H[Authoritative DB scope + source integrity checks]
    H --> C[Citations with exact source references]
    P --> X[Retired vector cleanup, source history retained]
    C --> E[Scoped original-source endpoint]
```

Capture is in `core/repository_snapshot.py`; publication is in `core/repository_ingest.py`.
`data/snapshots.py` owns scoped persistence and active-head preconditions.
`vector/snapshots.py` provides a read-only search view over selected namespaces.
`core/provenance.py` resolves and checks original source. Live retrieval, parent expansion,
and the ask/source routes use these components.

## Capture committed source without executing it

The capture command resolves a revision to a full commit and tree identity, lists tree
entries with NUL-delimited paths, and reads blobs by object ID. It does not checkout files,
run source, invoke text-conversion filters, or fetch remote objects. Dirty/untracked working
files are outside the captured commit. Git replacement objects and lazy fetching are disabled;
commands use argument lists and a deadline rather than a shell-built command string.

An explicit canonical relative path allowlist is required. A directory matches itself and
its descendants, not similarly named sibling directories. Supported source extensions are
`.py`, `.md`, `.txt`, and `.toml`. Known secret/local/generated paths are excluded and reported;
selected symlinks/submodules, non-UTF-8 source, and NUL-containing bodies are rejected. This
path policy is not a content-based secret scanner: review the allowlist and committed source
before importing a private repository.

Default limits are 256 files, 200,000 bytes per file, 4,000,000 selected source bytes,
4,000,000 tree-listing bytes, and 15 seconds per Git command. A size/count overflow rejects
capture rather than publishing an unlabeled partial corpus. The aggregate job can span many
commands; no separate whole-job deadline is implemented.

The manifest stores exact decoded UTF-8 text, Git object identities, file SHA-256 values,
allowlist, exclusions, policy, and limits. Its canonical digest is deterministic. Absolute
checkout paths are omitted. Manifests default to ignored `.repository_snapshots/` because
they contain source bodies. The CLI recaptures Git objects for publication; it does not offer
an HTTP endpoint accepting arbitrary filesystem paths or arbitrary uploaded manifests.

## Source identity and citation coordinates

`RepositorySnapshot` records workspace/source ownership, commit/tree, manifest digest,
embedding profile, expected prior head, and staging/ready state. Nullable document fields
bind the original text to a snapshot, repository path, blob, and content hash. Nullable child
fields record start/end character offsets and one-based inclusive line bounds. Existing
non-repository documents retain nullable provenance.

Children use the existing 450-word / 68-overlap policy. Their search text is whitespace
normalized as before, while the document retains its exact original layout. Character
offsets are Python Unicode code-point offsets into that text, with an exclusive end; lines
are counted by LF, including CRLF source. They are not UTF-8 byte or JavaScript UTF-16 offsets.
Clients should use the source endpoint's returned text instead of reslicing with another
runtime's string-index convention.

Snapshot/document/child UUIDs derive deterministically from the source, commit, path, ordinal,
and source bounds. Retrying the same source/commit therefore upserts the same vector IDs.
Another source gets different IDs. Changing content/policy for an already staged commit is
rejected. The current policy uses full snapshots and re-embeds unchanged files on a new
commit; incremental blob reuse and embedding caching remain future optimizations.

Before a repository passage reaches generation or source lookup, the server checks the
stored file hash, Git blob identity, derived UUIDs, complete span bounds, line coordinates,
normalized child text, and snapshot/source ownership. These are consistency checks against
the trusted captured DB record. They do not authenticate a maliciously rewritten database or establish authorship,
signed commits, or external repository freshness.

Citation objects gain an optional `source` reference containing repository key, full commit,
blob, path, content hash, and span coordinates. Existing citations have `source: null`.
The model still emits numbered citations; it cannot invent these server-assigned references.

`GET /knowledge-bases/{kb_id}/sources/chunks/{chunk_id}` returns the exact original span,
its reference, and `is_current`. It permits ready historical evidence within the current
workspace/KB. Missing, foreign, or unpublished evidence returns 404; an integrity mismatch
returns 409. The ask route returns generic 503 before generation for an integrity failure.

## Stage, publish, and recover

Publication uses a dedicated session and owns its commit boundaries:

1. Validate source/KB/workspace, manifest, model profile, and child budgets. Persist staged
   rows before external vector writes. Empty publication requires explicit `--allow-empty`.
2. Lock the source row, verify its expected head, and compare stored rows against freshly
   reconstructed capture expectations. Index batches of at most 32 children into that
   snapshot's own namespace. Reject invalid count/dimension/zero/non-finite vectors.
3. Commit ready state and the active commit pointer in one DB transaction, guarded by the
   expected prior head. A conflicting publication requires review, not an automatic overwrite.
4. Under a source lock, request deletion of retired snapshot vector namespaces. Retain their
   DB source text and children so old citations still resolve. Cleanup failure returns
   `cleanup_pending: true`; retrying the same import repairs it without duplicate evidence.

The importer caps children at 4096 and each normalized child must fit 16,384 UTF-8 bytes. These
are importer bounds, not tokenizer limits; an embedder input-limit failure also leaves the
snapshot staged. Retry currently re-embeds all children. Abandoned staging retention/garbage
collection and a background reconciliation queue remain open operational work.

Staged and retired namespaces are not searched. Dense search selects active namespaces from
scoped DB rows and combines their cosine results with the existing legacy namespace. Default
fanout is eight repository sources per KB (`REPOSITORY_MAX_ACTIVE_SOURCES`); excess fanout or
mixed active snapshot embedding-profile strings fails explicitly before query embedding.
The CLI checks its configured Ollama artifact after each embedding batch. Legacy index/model
compatibility still requires the existing versioned embedding migration discipline; changing
a model tag/configuration is not a substitute for re-indexing.

Current-revision filtering also applies to BM25, DB hydration, parent-position reads, and
document lists used by interview/synthesis digests. Older generated artifacts, interview
transcripts, and other connector sources do not gain revision lineage automatically. Tracking
and invalidating those derived records is still required for complete system-wide freshness.

Ready historical commits are not silently reactivated. `--restore` explicitly republishes an
old ready snapshot. `--rebase-staged` accepts the new active-head precondition after review;
it does not run Git rebase or change the chosen commit's content and can move the source
backward. Source rows are marked `manual`, so the OAuth source poller does not enqueue them.

The source row lock is held during indexing: this keeps same-source writers ordered but can
create long transactions. Real PostgreSQL concurrency/load behavior is not established by
SQLite tests. Database and vector storage do not share a transaction. In particular,
[Pinecone documents eventual query visibility](https://docs.pinecone.io/guides/data/check-data-freshness).
The current interface records successful write calls, not an LSN/readiness barrier; readiness
probes and failure/load tests are required before promising uninterrupted production cutover.

## Run and inspect

Apply the schema migration before starting this version of the API, including for legacy KBs:

```powershell
uv run alembic upgrade head
uv run python -m scripts.repository_snapshot --repo . --repository-key kt --include ai --include core --include data
```

Capture alone uses no database/model services. To publish, add `--publish --workspace-id <uuid>
--kb-id <uuid>`. The first run creates a manual source and returns its ID; updates **must reuse
`--source-id <uuid>`**. Creating a new source each time is a separate feed, not an idempotent
retry. Always review the selected revision and allowlist. Example update:

```powershell
uv run python -m scripts.repository_snapshot --repo . --repository-key kt --revision HEAD --include ai --publish --workspace-id <workspace_uuid> --kb-id <kb_uuid> --source-id <source_uuid>
```

Use the same allowlist and limits for retries of one commit. A changed policy needs a planned
source/index migration. A schema downgrade removes provenance metadata; back up history and
retire repository feeds before an operational downgrade. It is not the normal rollback for
a bad source revision; use explicit source restore for that.

The configured local PostgreSQL connection rejected authentication during this implementation
session, so the migration was not applied to that database. Correct `DATABASE_URL` locally
and run the upgrade before application use; do not paste credentials into chat.

## Reproducible validation and learning exercise

```powershell
uv run pytest -q
uv run ruff check .
uv run mypy .
uv run python -m evals.snapshot_smoke --revision 024e6835a1d07d2ff63a3dd539155a03cba8f8e3 --output snapshot-smoke.json
```

The [recorded smoke](results/2026-12-19-snapshot-smoke.json) captures committed
`ai/chunking.py`, embeds it with the real Nomic artifact, exercises live hybrid retrieval,
and resolves the exact source span. It uses isolated SQLite/in-memory vectors, leaves the
application DB and persistent indexes untouched, and runs no answer generation. One file /
one child is a functional trace, not a relevance benchmark or production latency measurement.

Tests cover actual temporary Git histories and special objects, dirty/untracked exclusion,
UTF-8/CRLF, allowlists/budgets, deterministic retries, interrupted writes, cleanup failure,
explicit restore/conflict acceptance, update/delete/rename publication, history/scoping,
API citations, malformed vectors/coordinates, and generation blocked on failed integrity.
Validation: 241 tests pass, repository-wide Ruff passes, and mypy passes for 110 source files.
The new migration is executed up/down against representative SQLite legacy tables, preserving
their rows, and its PostgreSQL DDL is compiled. This is not a real PostgreSQL upgrade test.

Trace an old citation after publishing a rename. Explain why staged vectors need a separate
namespace, which DB commit makes a revision current, and what remains true when cleanup fails.
Then distinguish commit identity, the active indexed commit, the working tree, and the remote
repository's latest state. Design an incremental blob-cache key before changing this policy.

See [ADR 0005](decisions/0005-versioned-source-provenance.md). Primary Git references:
[tree listing](https://git-scm.com/docs/git-ls-tree),
[raw object reads](https://git-scm.com/docs/git-cat-file), and
[revision verification](https://git-scm.com/docs/git-rev-parse). See also the
[Git object encoding reference](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects).
