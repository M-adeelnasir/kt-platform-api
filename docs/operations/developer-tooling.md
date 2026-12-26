# Persistent developer discovery

Repository publication now stores a versioned immutable developer artifact with each snapshot:
identifier-aware term frequencies, exact Python definition facts, and a conservative import
graph. The artifact commits with snapshot readiness and source-head activation. Failed vector
publication leaves the old current source/index visible. A new snapshot gets its own artifact;
explicit restoration selects its matching historical artifact. Searches never write indexes.

Migration `e4f5a6b7c8d9` creates `developer_indexes` with workspace and snapshot foreign keys.
Publication flushes snapshot, document, and chunk parents in FK order; PostgreSQL integration
tests cover the actual publication and subsequent persistent symbol lookup.

## Paged search and frontend contract

`GET /knowledge-bases/{kb_id}/developer-search` accepts:

| Parameter | Meaning |
| --- | --- |
| `query` | Identifier/text query, or exact qualified name for symbol mode |
| `kind=text` | BM25 over persisted term frequencies |
| `kind=symbol` | Exact persisted Python definition evidence |
| `language=python` | Python only; `all` includes other allowlisted text/code formats |
| `source_id` | Optional scoped repository source |
| `path` / `path_prefix` | Mutually exclusive exact file / literal directory filters |
| `top_k` | Page size, 1–10 |
| `cursor` | Previous response's `next_cursor`, with the same other parameters |

The response echoes the request, lists source heads and content revision, and includes exact
original excerpts, source coordinates, definition facts in symbol mode, ranked/scanned counts,
offset, and next cursor. `complete=false` preserves the distinction between indexed evidence
and an exhaustive language-server view. `unavailable_python_files` identifies files whose
definitions/imports could not be statically analyzed; their text can still be searched.

Cursor fingerprints bind workspace, KB, normalized query/filters/page size, content revision,
and active artifact identities. Query/scope/revision changes or malformed cursors return 409;
start again from the first page. Cursors are continuation positions, not authorization tokens.
Scope checks run independently on every request. Missing indexes/integrity/capacity failures
return 503; invalid filters return 422. Returned hit evidence is rehydrated and verified against
current scoped SQL source. The KB revision is checked again before returning the page.

This version admits eight active repository sources, 8,192 filtered records per search,
4,096 records and 32 MiB of serialized artifact per snapshot, and 128 KiB per response.
BM25 statistics use the filtered corpus, so scores from different filters are not comparable.
Only selected hit excerpts are rehydrated; artifact checksums and scope/head checks validate
the persistent search view. This is not a full integrity scan of every stored chunk on every
request. Artifact loading remains bounded by source/publication limits, not an RSS guarantee.

Client disconnect/cancellation signals stop search at phase/hit checkpoints before the request
session closes. This is cooperative cancellation, not preemptive interruption of a database
statement or native computation. SQL/service deadlines remain deferred deployment work.

## CLI and MCP

Existing symbol, reference, source, code-search, and investigation tools remain available.
MCP server 1.3.0 adds `kt_search_developer_index_v1(search)`. The GET-only async client and CLI
use the same typed paged API. Client/MCP cancellation still reaches pending HTTP requests.

```powershell
uv run --no-sync python -m scripts.code_discovery --kb-id KB-UUID search-index retrieve_candidates --kind symbol
uv run --no-sync python -m scripts.code_discovery --kb-id KB-UUID search-index retry --language all --path-prefix docs
# Repeat the identical query/filters with --cursor NEXT-CURSOR for another page.
```

### Use from a coding agent

Six read-only tools are available to any MCP client. With the API running, from this repository:

```powershell
claude mcp add continuity -- uv run --no-sync --extra agents python -m scripts.mcp_code_tools --kb-id KB-UUID
```

Then ask the agent, for example, "Use continuity to find where retrieve_candidates is defined and what
uses it." Every result names its repository, commit, path, and lines. The server is bound to one knowledge
base and can only read.

## Cross-file re-export candidates

Reference lookup accepts opt-in `follow_reexports=true` and `max_hops=1..4` (default 3).
Persisted, module-level explicit from-imports can link a definition through aliases and package
re-exports. Each returned match includes `via_modules`; imported loads reached this way use
`reexport_associated_load` and remain `candidate_only`. Original source spelling/coordinates
and the target revision are still verified.

```powershell
uv run --no-sync python -m scripts.code_discovery --kb-id KB-UUID find-references work --path src/pkg/impl.py --source-id SOURCE-UUID --module-root src --follow-reexports --max-hops 3
```

Traversal is cycle-safe, limited to 128 module/name candidates, and skips shadowed, star,
conditional, or dynamic exports. It does not resolve instance dispatch, runtime imports,
monkey-patching, arbitrary binding/control flow, or code behavior.

### Reference lookup limits

The lookup screens every indexed Python file in the source (at most 1,000) for the symbol or its
module name, then verifies and parses only the files that mention one. The scan compares whole
identifiers after NFKC normalization, and each screened file must still match its recorded
SHA-256, so altered text fails with 503 instead of hiding a reference. A re-exported name needs
the name itself: importing a module that merely also imports the target is not reported.

| Response field | Meaning |
| --- | --- |
| `files_checked` | Files that mention the target and were parsed (at most 128) |
| `files_ruled_out` | Files that mention neither name |
| `skipped_files` | Files that mention the target but are unparseable, over a per-file budget, or outside `module_root` |
| `matches_found` | Matches in checked files that have verified source evidence |
| `matches` | The first 64 of those, in path order; fewer if the 64 KiB response limit is reached |

When `matches_found` is larger than the number of `matches`, the list was cut. Show that to users.
More than 128 mentioning files, 2,048 of their chunks, or 2 MiB of their text still returns 503,
as does an ambiguous path for the target module or one of its re-exporting modules.

`files_ruled_out` and `matches_found` are additions to `kt-python-references-v1`. The bundled client
and MCP server reject unknown fields, so upgrade them together with the API.

## Backfill existing snapshots

Fresh publication creates artifacts automatically. For a previously published current source,
run this after the schema upgrade:

```powershell
uv run --no-sync python -m scripts.rebuild_developer_index --workspace-id WORKSPACE-UUID --kb-id KB-UUID --source-id SOURCE-UUID
```

The command locks the scoped repository source, validates its current evidence, and writes
only its missing immutable artifact. It is idempotent and needs no embedding or model server.
A differing existing artifact is refused; it is not silently overwritten. No application
database migration or backfill is performed by tests against the private integration server.

Independent search/reference relevance labels, instance-level language intelligence, a real
agent/IDE task study, and shared-deployment gates remain separate follow-up work. The APIs
above provide the backend contracts for the next frontend work.
