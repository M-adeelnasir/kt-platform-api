# Lesson 12 — Bound embedding work and measure its stages

Implemented and measured: 2026-12-20. Cache reuse remains disabled by default.

This slice addresses milestone 8: bounded document embedding batches, scoped computation
reuse, and stage traces. The snapshot importer already used 32-chunk batches. Ordinary
text ingestion sent every chunk in a single model request. Both paths now use
one document embedding service and adds a process-local LRU behind a disabled setting.

## Validation status

All 346 tests pass, mypy passes for 133 source files, and Ruff passes. The earlier execution
block is resolved. The [real report](results/2026-12-20-embedding-cache.json) measures ten
requests per variant on a warmed Nomic model, with two distinct frozen source inputs and
two duplicates per request. Every paired empty/warm request preserves exact vector values
and ordering, with zero failures.

| Application cache state | Request p50 ms | Request p95 ms |
| --- | --- | --- |
| Disabled | 2059.91 | 2336.67 |
| Empty on each trial | 2564.69 | 2708.96 |
| Warm after paired empty request | 168.54 | 226.60 |

The warm-cache result avoids embedding inference; inventory checks remain. Empty-cache
requests are slower than disabled requests in this experiment. Two retained vectors use
12,288 packed bytes. These small serial timings are a workload-specific tradeoff, not a
deployment speedup or quality estimate. The model was warmed; cold model startup was not
measured. Full API/DB/vector load and shared-worker retention remain open.

## The cache contract

The cache retains document embedding vectors in process memory. Keys combine:

1. Workspace, knowledge base, and source UUIDs.
2. Provider endpoint, model name, resolved artifact digest, dimensions, document/query
   prefixes, adapter version, document task, and `truncate=False`.
3. SHA-256 of the exact document text sent to the adapter before its task prefix.

There is no text normalization in the cache. Whitespace, Unicode normalization, case, and
headers affect the key whenever they affect the embedded input. Chunking happens first;
existing word-window normalization therefore remains part of that earlier policy.

Source commit and chunk ID are deliberately absent from the computation key. An unchanged
input can reuse its vector across commits in the same source scope. Publication still
creates/upserts the new commit's chunk IDs and metadata, and the existing DB/source checks
decide which evidence is current. Reusing an embedding does not reuse an old citation.

The cache is separate from query retrieval: query embeddings remain uncached, and corpus
changes do not require query-cache versioning in this slice. Scope keys partition data;
callers must still establish authorization through the database. Ordinary ingestion now
checks the source's workspace/KB relationship before embedding work.

## Identity and correctness

Enabling reuse requires `EMBED_CACHE_MODEL_DIGEST`, an exact 64-character artifact digest
reported by the local Ollama model inventory. The adapter resolves model identity before
and after every cache-enabled embedding call, including an all-hit call. A mismatch or
unavailable inventory fails the operation. Successful misses enter the cache only after
all batches in that service call validate and the final identity check passes.

Both count and vector validation remain mandatory: correct dimensions, numeric finite
components, and a nonzero vector. Duplicate exact inputs within one service call are
computed once and expanded back into original order. Each returned vector is independently
copied. Cached payload uses float64 arrays to preserve the model adapter's Python float
values; this slice introduces no quantization or approximate lookup.

Before/after identity checks are observations, not an atomic lock on Ollama model management.
Serving assumes administrators keep the pinned model tag stable. A concurrent change and
restoration between observations is outside this guarantee. Use an operationally immutable
deployment artifact. Cache keys also cannot make an old vector index compatible with a
new embedding model: model/index migration and query-profile consistency remain separate gates.

## Capacity, retention, and concurrency

- Service requests admit at most 4,096 inputs and 8 MiB of raw UTF-8 input. Individual
  texts must fit a batch. Default batches admit 32 unique texts and 65,536 raw UTF-8 bytes.
  Prefix/JSON transport overhead is additional; these are source-text byte limits.
- Ordinary ingestion uses the service over one document's chunks. Repository publication
  preserves its outer 32-chunk embed/upsert blocks, keeping vector buffering bounded there.
  Successful earlier blocks can retain valid computation if a later publication block fails;
  staged publication still prevents partially indexed snapshots becoming current.
- Default cache limits are 2,048 entries, 16 MiB of packed float64 payload, and 900 seconds
  since insertion. Hits update LRU order and do not extend TTL. Entry/key/Python overhead
  is additional and bounded by entry count. Expiry is opportunistic on cache operations.
- An entry larger than the payload budget is returned to its caller without retention.
  LRU eviction and TTL change performance, not the requested embedding result.
- Locks cover short map operations. Model calls run outside them. Concurrent misses can
  compute the same input more than once; single-flight request coalescing is deferred.
- `EmbeddingCache.invalidate(workspace_id, knowledge_base_id=..., source_id=...)` evicts
  matching entries and advances one global generation counter. An already-running call
  cannot refill the cache after invalidation; a conservative fence also skips other
  in-flight writes. No unbounded per-scope epoch map is kept.
- This is a per-process cache. API and Celery processes do not share entries or invalidations.
  Existing application deletion/disconnect endpoints do not provide a complete distributed
  retention lifecycle. Cross-worker purge acknowledgements and shared-cache policy remain
  rollout gates. Restarting a process clears its cache; TTL bounds retained entry age.

The existing Ollama adapter timeout remains per model request. A whole-ingestion deadline,
concurrency/rate budget, retry strategy, and load envelope are still open. Bounded input
and batch sizes alone do not establish an interactive latency guarantee.

## Stage traces

`ai/telemetry.py` produces request-local structured `pipeline_trace` INFO records. Each has
a random trace ID, optional parent trace ID, operation, status, error class, first failing
stage, wall-clock elapsed time, stage milliseconds, and integer counters. Exception messages,
source text, question text, source IDs, cache keys, and provider credentials are excluded.

Trace operations cover ordinary ingestion, repository publication, document embedding,
candidate retrieval, live retrieval, provenance/source-fact work, grounded generation,
claim verification, and the complete answer path. Child operations correlate to their
caller. Stage timers accumulate repeated work; parent timings include child work, so
adding all parent and child values double counts it. Uninstrumented overhead remains in
the operation total. These traces are instrumentation, not a tracing backend or an SLO.

Embedding counters distinguish total inputs, unique inputs, duplicate elimination, cache
hits/misses on unique keys, provider calls/inputs, and writes. The identity stage includes
metadata probes on warm hits. Retrieval separately times query embedding, dense/lexical
search, and fusion. Generation times model work and verifier initialization separately.

## Reproduce the planned measurement

```powershell
.venv\Scripts\python.exe -m mypy .
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m evals.embedding_cache --requests 10 `
  --output docs/engineering/results/2026-12-20-embedding-cache.json
```

The runner captures committed `ai/chunking.py` and `ai/retrieval.py` at `6df3a37`, uses real
Nomic embeddings, and compares cache-disabled, empty-cache, and warm-cache requests. It
warms the model first: "empty cache" refers to application entries, not cold model startup.
Disabled requests run first; empty/warm requests are paired. Each pair requires exact
vector/order equality. The corpus contains duplicates to expose deduplication counters.

The report includes every request trace, nearest-rank p95, p50, request count,
concurrency one, CPU/platform, input/source/implementation/model hashes, batching, memory
payload limits, and cache state. Both disabled and cached cases use the same batching and
deduplication service. This isolates reuse from changes in those features. No generation,
reserved retrieval questions, application DB, or persistent vector writes are involved.
The small corpus and serial run cannot establish deployment load behavior or retrieval quality.

Enable only after validation, by setting `EMBED_CACHE_ENABLED=true` and the matching local
digest in local configuration, then restarting the affected processes. Keep the default
false until the correctness tests and measurements have actually passed.

## Teach-back and remaining work

Explain why input equality is insufficient without scope/model/prefix identity. Predict
what happens on a rename, changed commit, new prefix, changed digest, expired TTL, and purge
during inference. Trace one cache hit to its newly published evidence ID. Explain why a
warm cache still performs identity probes and why this cache will not fix the previous
102-second answer-generation time.

Next: measure real PostgreSQL/vector-backend ingestion and full
answer load; establish deadlines and concurrency budgets; study embedding reuse/retention
across workers; then compare supported ANN tuning and quantization with an exact-search
reference and fresh quality checks. The already-pending PostgreSQL migration still requires
valid local credentials. No schema migration is added by this cache slice.

Primary sources: [Ollama embedding API](https://docs.ollama.com/api/embed) documents batched
inputs and error behavior with truncation disabled;
[model inventory](https://docs.ollama.com/api/tags) exposes artifact digests.
